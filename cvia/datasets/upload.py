"""Upload ingestion: a ZIP of a dataset collection (or of an image batch) -> a loaded, validated dataset.

Pipeline for :func:`ingest_zip`:

1. **Safe extraction** with :func:`cvia.core.archive.safe_extract_zip` into ``dest`` (traversal, link, bomb,
   member-count, encryption and file-type defences; see that module). Archive errors are re-raised as
   :class:`DatasetUploadError` with the archive's machine-readable code.
2. **Image-count pre-check**: if the archive holds more image files than ``limits.max_images_per_dataset`` the
   upload is refused (``too_many_images``) before any parsing.
3. **Collection-root discovery**: single-folder wrappers (``my_dataset.zip -> my_dataset/…``) are unwrapped,
   then the shallowest directory (breadth-first, depth <= 4, sorted) that is a collection (has
   ``contributions/``), a COCO/YOLO submission, or a parent of submissions is used.
4. :func:`cvia.datasets.loader.load_collection` with the same ``limits``. Skipped archive members are reported
   as dataset issues (grouped by reason), and so are extracted files that lie outside the located collection
   root (``archive_content_outside_collection``), so the audit shows exactly what was *not* examined.

:func:`ingest_image_zip` does the same for an images-only batch (shift assessment / reference set): only image
extensions and ``batch.json`` / ``reference.json`` are extracted, and the images are listed with
:func:`cvia.datasets.loader.load_image_folder`.

On any error the files extracted by the failed call are removed. ``dest`` must be a new or empty directory.
"""

from __future__ import annotations

import os
import shutil
from collections import defaultdict
from pathlib import Path

from cvia.config import Limits
from cvia.core.archive import ArchiveError, ExtractionReport, safe_extract_zip
from cvia.core.dataset_model import Dataset
from cvia.core.imageio import IMAGE_EXTENSIONS, is_image_path
from cvia.datasets.common import is_link, issue
from cvia.datasets.loader import detect_format, load_collection, load_image_folder

MAX_ROOT_SEARCH_DEPTH = 4
IMAGE_BATCH_EXT = set(IMAGE_EXTENSIONS) | {".json"}
_HARMLESS_SKIPS = ("hidden/system file",)


class DatasetUploadError(ValueError):
    """Upload rejected. ``code`` is machine-readable (archive codes are propagated unchanged).

    Codes raised here: ``destination_not_empty``, ``invalid_destination``, ``empty_archive``,
    ``no_submission_found``, ``no_images_found``, ``too_many_images``, plus every
    :class:`~cvia.core.archive.ArchiveError` code
    (``upload_too_large``, ``bad_zip``, ``too_many_members``, ``archive_too_large``, ``zip_bomb``,
    ``path_traversal``, ``duplicate_member``, ``encrypted_member``, ``corrupt_member``, ...).
    """

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _prepare_dest(dest: Path) -> bool:
    """Create ``dest`` (returns True if created) or check that it is empty."""
    if is_link(dest):
        raise DatasetUploadError("invalid_destination", f"extraction directory {dest} is a link; not followed")
    if dest.exists():
        if not dest.is_dir():
            raise DatasetUploadError("destination_not_empty", f"{dest} exists and is not a directory")
        if any(dest.iterdir()):
            raise DatasetUploadError("destination_not_empty", f"extraction directory {dest} is not empty")
        return False
    dest.mkdir(parents=True)
    return True


def _cleanup(dest: Path, created: bool) -> None:
    if created:
        shutil.rmtree(dest, ignore_errors=True)
        return
    for child in list(dest.iterdir()) if dest.is_dir() else []:
        if not is_link(child) and child.is_dir():
            shutil.rmtree(child, ignore_errors=True)
        else:  # regular file, or a link (removed itself; its target is never touched)
            try:
                child.unlink()
            except OSError:
                try:
                    os.rmdir(child)  # a Windows junction is removed like an empty directory
                except OSError:
                    pass


def _extract(data: bytes, dest: Path, limits: Limits, allowed_ext: set[str] | None) -> ExtractionReport:
    try:
        return safe_extract_zip(data, dest, limits, allowed_ext=allowed_ext)
    except ArchiveError as e:
        raise DatasetUploadError(e.code, f"archive rejected: {e}") from e


def _visible_children(d: Path) -> tuple[list[Path], list[Path]]:
    dirs: list[Path] = []
    files: list[Path] = []
    try:
        with os.scandir(d) as it:
            for e in sorted(it, key=lambda x: x.name):
                is_junction = getattr(e, "is_junction", None)  # Python >= 3.12
                if e.name.startswith(".") or e.name == "__MACOSX" or e.is_symlink() or \
                        (is_junction is not None and is_junction()):
                    continue
                if e.is_dir(follow_symlinks=False):
                    dirs.append(Path(e.path))
                elif e.is_file(follow_symlinks=False):
                    files.append(Path(e.path))
    except OSError:
        pass
    return dirs, files


def _unwrap(d: Path) -> Path:
    """Descend through directories that contain nothing but a single sub-directory."""
    for _ in range(16):
        dirs, files = _visible_children(d)
        if len(dirs) == 1 and not files:
            d = dirs[0]
        else:
            break
    return d


def _is_collection_root(d: Path) -> bool:
    if (d / "contributions").is_dir():
        return True
    if detect_format(d) is not None:
        return True
    dirs, _files = _visible_children(d)
    return any(detect_format(s) is not None for s in dirs)


def locate_collection_root(extracted: Path) -> Path | None:
    """Directory inside ``extracted`` to hand to :func:`load_collection` (None if nothing recognisable)."""
    start = _unwrap(extracted)
    frontier = [start]
    for _depth in range(MAX_ROOT_SEARCH_DEPTH + 1):
        nxt: list[Path] = []
        for d in frontier:
            if _is_collection_root(d):
                return d
            dirs, _files = _visible_children(d)
            nxt.extend(dirs)
        frontier = nxt
        if not frontier:
            break
    return None


def _skipped_issues(ds: Dataset, report: ExtractionReport) -> None:
    by_reason: dict[str, list[str]] = defaultdict(list)
    for name, reason in report.skipped:
        by_reason[reason].append(name)
    for reason, names in sorted(by_reason.items()):
        severity = "info" if reason in _HARMLESS_SKIPS else "low"
        issue(ds.issues, "archive_member_skipped", severity,
              f"{len(names)} archive member(s) not extracted ({reason}), e.g. {names[0]!r}; they were not examined",
              details={"reason": reason, "count": len(names), "examples": names[:10]})


def _outside_root_issue(ds: Dataset, report: ExtractionReport, root: Path) -> None:
    """Extracted files outside the located collection root are not audited: report them."""
    try:
        rel_root = root.resolve().relative_to(report.root).as_posix()
    except ValueError:
        return
    if rel_root in ("", "."):
        return
    prefix = rel_root.casefold() + "/"
    outside = [p for p in report.extracted if not p.casefold().startswith(prefix)]
    if not outside:
        return
    n_img = sum(1 for p in outside if is_image_path(p))
    issue(ds.issues, "archive_content_outside_collection", "low" if n_img else "info",
          f"{len(outside)} extracted file(s) ({n_img} image(s)) lie outside the collection root {rel_root!r} "
          f"and were not loaded or audited, e.g. {outside[0]!r}",
          details={"collection_root": rel_root, "count": len(outside), "n_images": n_img,
                   "examples": outside[:10]})


def ingest_zip(data: bytes, dest: Path, limits: Limits, name: str | None = None) -> Dataset:
    """Safely extract an uploaded dataset ZIP into ``dest`` and load it (see module docstring)."""
    dest = Path(dest)
    created = _prepare_dest(dest)
    try:
        report = _extract(data, dest, limits, None)
        if not report.extracted:
            reasons = sorted({r for _n, r in report.skipped})
            raise DatasetUploadError("empty_archive", "the archive contains no accepted files"
                                     + (f" (skipped: {'; '.join(reasons)})" if reasons else ""))
        n_img = sum(1 for p in report.extracted if is_image_path(p))
        if n_img > limits.max_images_per_dataset:
            raise DatasetUploadError("too_many_images", f"the archive contains {n_img} images; the limit is "
                                     f"{limits.max_images_per_dataset}")
        root = locate_collection_root(report.root)
        if root is None:
            raise DatasetUploadError(
                "no_submission_found",
                "no COCO or YOLO submission found: expected a COCO annotation JSON with an 'images' list "
                "(e.g. annotations.json + images/), a YOLO layout (data.yaml or classes.txt/obj.names with "
                "labels/*.txt), or a collection with contributions/<contributor>/ folders")
        ds = load_collection(root, name=name, limits=limits)
        if any(i.code == "too_many_images" for i in ds.issues):
            raise DatasetUploadError("too_many_images", f"the dataset has more than {limits.max_images_per_dataset} "
                                     "images")
        if not ds.images:
            raise DatasetUploadError("no_images_found", "the submission(s) were recognised but reference no images")
        _skipped_issues(ds, report)
        _outside_root_issue(ds, report, root)
        return ds
    except BaseException:
        _cleanup(dest, created)
        raise


def ingest_image_zip(data: bytes, dest: Path, limits: Limits) -> tuple[list[tuple[str, Path]], dict]:
    """Safely extract an images-only ZIP (shift batch / reference set) and list its images.

    Returns ``(items, meta)`` exactly like :func:`load_image_folder`, with ``meta["archive_sha256"]`` and
    ``meta["skipped_members"]`` (``[{"name", "reason"}]``, at most 50) added.
    """
    dest = Path(dest)
    created = _prepare_dest(dest)
    try:
        report = _extract(data, dest, limits, IMAGE_BATCH_EXT)
        n_img = sum(1 for p in report.extracted if is_image_path(p))
        if n_img == 0:
            raise DatasetUploadError("no_images_found", "the archive contains no accepted image files "
                                     f"({', '.join(sorted(IMAGE_EXTENSIONS))})")
        if n_img > limits.max_shift_images:
            raise DatasetUploadError("too_many_images", f"the archive contains {n_img} images; the limit is "
                                     f"{limits.max_shift_images}")
        root = _unwrap(report.root)
        items, meta = load_image_folder(root, limits=limits, max_images=limits.max_shift_images)
        if not items:
            raise DatasetUploadError("no_images_found", "no readable images in the archive "
                                     f"({len(meta.get('rejected', []))} rejected)")
        meta["archive_sha256"] = report.archive_sha256
        meta["skipped_members"] = [{"name": n, "reason": r} for n, r in report.skipped[:50]]
        return items, meta
    except BaseException:
        _cleanup(dest, created)
        raise
