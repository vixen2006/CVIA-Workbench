"""Collection loader: one or more contributor submissions (COCO and/or YOLO) -> :class:`Dataset`.

Supported inputs:

* a *collection* directory with ``contributions/<CONTRIBUTOR>/`` sub-directories (each COCO or YOLO), plus an
  optional ``taxonomy.json`` defining the canonical class list;
* a directory whose immediate sub-directories are submissions;
* a single COCO or YOLO submission directory (images may carry per-image ``contributor`` metadata, which
  splits one file into several contributors).

``taxonomy.json``: ``{"classes": ["vehicle", ...], "aliases": {"car": "vehicle"}}`` (``classes`` entries may
also be ``{"name": ...}`` objects; a bare JSON list is accepted). Class mapping is **by normalised name**
against this taxonomy, so contributors may use different category ids / index orders. Without a taxonomy the
canonical classes are learned from the submitted names (reported as an info issue, because synonyms cannot
be unified). Each submission's ``submission.json`` may declare ``contributor`` and ``format``.

Every referenced image is header-probed (no pixel decode) and SHA-256 hashed with a single open while its
submission is parsed; boxes are then validated against the actual image size. Structural problems become
:class:`~cvia.core.dataset_model.ValidationIssue` objects (the ``structural`` detector turns them into
findings) — the loader never raises for bad *content*, only for a missing root directory.

Invariants guaranteed to consumers: image ids are ``<contributor>/<relative POSIX path>`` and unique;
annotation ids are unique; every annotation label appears in ``Dataset.categories``; no file outside the
submission roots is read and symbolic links are never followed; the number of images/annotations loaded is
bounded by ``Limits`` (excess is dropped and reported as a high-severity issue, never silently); at most
:data:`~cvia.datasets.common.MAX_ISSUES_PER_CODE` issues are kept per (code, contributor), the remainder being
counted in one summary issue (``details["suppressed"]`` / ``details["total"]``).

Contributor identity: ``submission.json`` ``contributor`` wins; otherwise the submission's directory name
inside a collection; a lone submission loaded directly may take a COCO ``info.contributor``. Per-image
``contributor`` fields / ``metadata.csv`` columns split a submission further. Directories next to the
submissions that are neither COCO nor YOLO are reported (``unrecognized_directory``) because their files are
not audited.

``Dataset.manifest_sha256`` binds, per image: id, contributor, batch, file SHA-256, the SHA-256 of the
annotation source it came from (the COCO JSON or the YOLO label file), for YOLO the SHA-256 of the class-names
file (``data.yaml`` / ``classes.txt`` ...), and the canonical boxes; plus the canonical category list. Any
change to an image byte, an annotation-file byte or a class-names-file byte changes the digest; re-loading
unchanged data reproduces it, independent of where the collection is stored. Sidecar metadata
(``submission.json``, ``metadata.csv``, ``taxonomy.json``) is bound through the values parsed from it
(contributor, batch, categories), so a formatting-only edit of those files does not change the digest.
"""

from __future__ import annotations

from pathlib import Path

from cvia.config import LOCAL_LIMITS, Limits
from cvia.core.canonical import digest_json, fixed
from cvia.core.dataset_model import Dataset, ImageRecord, Submission, ValidationIssue
from cvia.core.hashing import sha256_file
from cvia.core.imageio import is_image_path
from cvia.datasets.coco import find_annotation_file, load_coco
from cvia.datasets.common import (
    MAX_ISSUES_PER_CODE,
    MAX_SMALL_FILE_BYTES,
    ClassMapper,
    FileIndex,
    IssueLog,
    LoadContext,
    class_name_ok,
    clean_contributor,
    inspect_image,
    is_link,
    issue,
    json_budget,
    normalize_class_name,
    parse_json_bytes,
    read_bytes_bounded,
    walk_budget,
)
from cvia.datasets.yolo import has_yolo_signals, load_yolo

BBOX_TOL = 0.5  # pixels of tolerated overrun (sub-pixel rounding in annotation tools)
BBOX_LOW_OVERRUN_PX = 5.0  # overrun below max(this, 2% of the image side) is "low" severity
MANIFEST_VERSION = 2
UNRECOGNISED_SCAN_FILES = 2000  # files counted per unrecognised directory (for the coverage issue)
SPLIT_DIR_NAMES = {"train", "training", "val", "valid", "validation", "test", "testing"}


def _read_submission_json(sd: Path) -> tuple[dict, str | None]:
    p = sd / "submission.json"
    if not p.is_file() or is_link(p):
        return {}, None
    try:
        meta = parse_json_bytes(read_bytes_bounded(p, MAX_SMALL_FILE_BYTES))
    except (OSError, ValueError) as e:
        return {}, str(e)
    if not isinstance(meta, dict):
        return {}, "submission.json is not a JSON object"
    return meta, None


def detect_format(root: Path) -> str | None:
    """``"coco"``, ``"yolo"`` or None for a submission directory (declared format wins)."""
    root = Path(root)
    if not root.is_dir():
        return None
    meta, _err = _read_submission_json(root)
    fmt = str(meta.get("format", "")).strip().lower()
    if fmt in ("coco", "yolo"):
        return fmt
    if find_annotation_file(root) is not None:
        return "coco"
    if has_yolo_signals(root):
        return "yolo"
    return None


def _read_taxonomy(root: Path, issues: list[ValidationIssue], max_bytes: int
                   ) -> tuple[list[str] | None, dict[str, str]]:
    cands = [root / "taxonomy.json"]
    if root.parent.name.lower() == "contributions":
        cands.append(root.parent.parent / "taxonomy.json")
    for p in cands:
        if not p.is_file() or is_link(p):
            continue
        try:
            data = parse_json_bytes(read_bytes_bounded(p, max_bytes))
        except (OSError, ValueError) as e:
            issue(issues, "malformed_taxonomy", "medium", f"taxonomy.json unreadable ({e}); class names are learned "
                  "from the submissions instead")
            return None, {}
        raw_classes = data.get("classes") if isinstance(data, dict) else data
        classes: list[str] = []
        ok = isinstance(raw_classes, list) and bool(raw_classes)
        for c in raw_classes if isinstance(raw_classes, list) else []:
            name = c.get("name") if isinstance(c, dict) else c
            if not class_name_ok(name):
                ok = False
                break
            classes.append(str(name))
        if not ok:
            issue(issues, "malformed_taxonomy", "medium", "taxonomy.json has no usable 'classes' list; class names "
                  "are learned from the submissions instead")
            return None, {}
        norm = [normalize_class_name(c) for c in classes]
        if len(set(norm)) != len(norm):
            issue(issues, "taxonomy_duplicate_class", "low", "taxonomy.json lists the same class more than once "
                  "(after name normalisation); duplicates are ignored")
        aliases_raw = data.get("aliases") if isinstance(data, dict) else None
        aliases = {str(k): v for k, v in aliases_raw.items() if class_name_ok(str(k)) and class_name_ok(v)} \
            if isinstance(aliases_raw, dict) else {}
        return classes, aliases
    return None, {}


def _visible_subdirs(d: Path, links: list[str], prefix: str = "") -> list[Path]:
    """Non-hidden sub-directories of ``d``; symbolic links / junctions are appended to ``links``, never followed."""
    out: list[Path] = []
    try:
        entries = sorted(d.iterdir())
    except OSError:
        return out
    for p in entries:
        if p.name.startswith(".") or p.name == "__MACOSX":
            continue
        if is_link(p):
            links.append(prefix + p.name)
        elif p.is_dir():
            out.append(p)
    return out


def _submission_dirs(root: Path) -> tuple[list[Path], list[Path], list[str]]:
    """(submission directories, unrecognised sibling directories, skipped links) for a collection root."""
    links: list[str] = []
    contrib = root / "contributions"
    if is_link(contrib):
        return [], [], ["contributions"]
    if contrib.is_dir():
        return _visible_subdirs(contrib, links, "contributions/"), [], links
    if detect_format(root):
        return [root], [], links
    subs, other = [], []
    for p in _visible_subdirs(root, links):
        (subs if detect_format(p) else other).append(p)
    return subs, other, links


def _report_unrecognised(dirs: list[Path], issues: list[ValidationIssue]) -> None:
    """Directories next to the submissions that are neither COCO nor YOLO are not audited: say so."""
    for d in dirs:
        idx = FileIndex.build(d, UNRECOGNISED_SCAN_FILES)
        if not idx.files:
            continue
        n_img = sum(1 for k in idx.files if is_image_path(k))
        more = "at least " if idx.truncated else ""
        issue(issues, "unrecognized_directory", "low" if n_img else "info",
              f"{d.name}/ is neither a COCO nor a YOLO submission; its {more}{len(idx.files)} file(s) "
              f"({more}{n_img} image(s)) were not loaded or audited", submission=d.name,
              details={"n_files": len(idx.files), "n_images": n_img, "truncated": idx.truncated})


def load_collection(root: str | Path, name: str | None = None, limits: Limits | None = None,
                    hash_files: bool = True) -> Dataset:
    """Load a multi-contributor collection (see module docstring). Raises only if ``root`` is not a directory."""
    root = Path(root).resolve()
    limits = limits or LOCAL_LIMITS
    issues = IssueLog()
    if not root.is_dir():
        raise FileNotFoundError(f"dataset directory not found: {root}")
    taxonomy, aliases = _read_taxonomy(root, issues, json_budget(limits))
    mapper = ClassMapper(taxonomy, aliases)
    ctx = LoadContext.create(limits, mapper, issues, hash_files=hash_files)

    images: list[ImageRecord] = []
    submissions: list[Submission] = []
    subs_dirs, unrecognised, links = _submission_dirs(root)
    split_like: list[str] = []
    if not subs_dirs:
        issue(issues, "empty_dataset", "high", "no COCO or YOLO submission found in the collection")
    if links:
        issue(issues, "symlink_skipped", "medium",
              f"{len(links)} linked submission folder(s) ignored (symbolic links / junctions are never followed, "
              "so nothing outside the collection root is read)", details={"paths": links[:20]})
    _report_unrecognised(unrecognised, issues)
    for sd in subs_dirs:
        meta, meta_err = _read_submission_json(sd)
        if meta_err:
            issue(issues, "malformed_submission_manifest", "low", f"{sd.name}/submission.json unreadable: {meta_err}",
                  submission=sd.name)
        declared = clean_contributor(meta.get("contributor"))
        contributor = declared or clean_contributor(sd.name) or "contributor"
        fmt = detect_format(sd)
        if fmt is None:
            issue(issues, "unknown_submission_format", "high", f"{sd.name}: neither a COCO nor a YOLO layout",
                  contributor=contributor, submission=sd.name)
            continue
        index = FileIndex.build(sd, walk_budget(limits))
        if index.truncated:
            issue(issues, "too_many_files", "high",
                  f"{sd.name}: more than {walk_budget(limits)} files; the directory walk was truncated",
                  contributor=contributor, submission=sd.name)
        if index.symlinks:
            issue(issues, "symlink_skipped", "medium",
                  f"{sd.name}: {len(index.symlinks)} symbolic link(s)/junction(s) ignored (links are never followed)",
                  contributor=contributor, submission=sd.name, details={"paths": index.symlinks[:20]})
        if index.unsupported_names:
            issue(issues, "unsupported_file_name", "low",
                  f"{sd.name}: {len(index.unsupported_names)} file(s) with a backslash in the name were ignored",
                  contributor=contributor, submission=sd.name, details={"paths": index.unsupported_names[:20]})
        if index.unreadable_dirs:
            issue(issues, "unreadable_directory", "medium",
                  f"{sd.name}: {len(index.unreadable_dirs)} directory(ies) could not be listed",
                  contributor=contributor, submission=sd.name, details={"paths": index.unreadable_dirs[:20]})
        if fmt == "coco":
            # inside a collection the directory name *is* the declared identity; a COCO file's info.contributor
            # (often the annotation tool's name) may only name a lone submission that is loaded directly
            recs, sub = load_coco(sd, contributor, ctx, index, declared=declared is not None or sd != root)
        else:
            recs, sub = load_yolo(sd, contributor, ctx, index)
        images.extend(recs)
        submissions.append(sub)
        if sd != root and declared is None and sd.name.casefold() in SPLIT_DIR_NAMES:
            split_like.append(sd.name)

    if split_like:
        issue(issues, "split_named_submissions", "info",
              f"submission folder(s) {', '.join(split_like)} are named like dataset splits and are treated as "
              "separate contributors; if they are splits of one contributor's export, declare the same "
              "'contributor' in each folder's submission.json", details={"folders": split_like})
    if ctx.dropped_images:
        issue(issues, "too_many_images", "high",
              f"{len(images) + ctx.dropped_images} images found; only the first {len(images)} "
              f"(limit {limits.max_images_per_dataset}) were loaded and audited",
              details={"found": len(images) + ctx.dropped_images, "loaded": len(images),
                       "limit": limits.max_images_per_dataset})
    if ctx.dropped_annotations:
        issue(issues, "too_many_annotations", "high",
              f"{ctx.dropped_annotations} annotations beyond the limit were not loaded",
              details={"dropped": ctx.dropped_annotations})
    if taxonomy is None and images:
        issue(issues, "taxonomy_absent", "info",
              f"no taxonomy.json declared: {len(mapper.order)} canonical classes were learned from submitted names "
              "(normalised); contributors that use different names for the same class are not unified",
              details={"classes": list(mapper.order)})

    _dedupe_ids(images, issues)
    _dedupe_annotation_ids(images, issues)
    _validate(images, issues)
    categories = list(mapper.order)
    extra_labels = sorted({a.label for r in images for a in r.annotations} - set(categories))
    categories += extra_labels
    ds = Dataset(name=name or root.name, root=root, images=images, categories=categories, submissions=submissions,
                 issues=issues.finalize())
    ds.manifest_sha256 = manifest_digest(ds, hash_files=hash_files)
    return ds


def _dedupe_ids(images: list[ImageRecord], issues: list[ValidationIssue]) -> None:
    """Make image ids unique (two submissions may declare the same contributor and relative path)."""
    seen: dict[str, int] = {}
    for rec in images:
        if rec.image_id not in seen:
            seen[rec.image_id] = 0
            continue
        seen[rec.image_id] += 1
        old = rec.image_id
        new = f"{old}~{seen[old]}"
        while new in seen:
            seen[old] += 1
            new = f"{old}~{seen[old]}"
        seen[new] = 0
        rec.image_id = new
        for a in rec.annotations:
            a.image_id = new
            if a.ann_id.startswith(old + "#"):
                a.ann_id = new + a.ann_id[len(old):]
        issue(issues, "duplicate_image_path", "low",
              f"image id {old!r} occurs more than once (same contributor and path); renamed to {new!r}",
              contributor=rec.contributor, submission=rec.extra.get("submission"), image_id=new)


def _dedupe_annotation_ids(images: list[ImageRecord], issues: list[ValidationIssue]) -> None:
    """Guarantee globally unique annotation ids.

    Submitted ids of different JSON types can render identically (``5`` and ``"5"``), so uniqueness of the raw
    keys does not imply uniqueness of the rendered ids.
    """
    seen: set[str] = set()
    for rec in images:
        for a in rec.annotations:
            if a.ann_id not in seen:
                seen.add(a.ann_id)
                continue
            old, k = a.ann_id, 1
            while f"{old}~{k}" in seen:
                k += 1
            a.ann_id = f"{old}~{k}"
            seen.add(a.ann_id)
            issue(issues, "duplicate_annotation_id", "low",
                  f"annotation id {old!r} occurs more than once; renamed to {a.ann_id!r}",
                  contributor=rec.contributor, submission=rec.extra.get("submission"), image_id=rec.image_id,
                  ann_id=a.ann_id)


def _validate(images: list[ImageRecord], issues: list[ValidationIssue]) -> None:
    for rec in images:
        sub = rec.extra.get("submission")
        if rec.path is None:
            rec.readable = False
            continue
        if rec.width is None or rec.height is None:
            continue
        if rec.declared_width is not None and rec.declared_height is not None and \
                (rec.declared_width != rec.width or rec.declared_height != rec.height):
            issue(issues, "dimension_mismatch", "medium",
                  f"{rec.file_name}: declared {rec.declared_width}x{rec.declared_height}, actual {rec.width}x{rec.height}",
                  contributor=rec.contributor, submission=sub, image_id=rec.image_id,
                  details={"declared": [rec.declared_width, rec.declared_height], "actual": [rec.width, rec.height]})
        if rec.source_format == "coco" and not rec.extra.get("n_label_entries"):
            issue(issues, "image_without_labels", "info", f"{rec.file_name} has no annotations (background image)",
                  contributor=rec.contributor, submission=sub, image_id=rec.image_id)
        W, H = rec.width, rec.height
        low_px = max(BBOX_LOW_OVERRUN_PX, 0.02 * max(W, H))
        for a in rec.annotations:
            x, y, w, h = a.bbox
            if w <= 0 or h <= 0:
                issue(issues, "bbox_non_positive", "medium", f"{a.source_ref}: box has non-positive size {w:.1f}x{h:.1f}",
                      contributor=rec.contributor, submission=sub, image_id=rec.image_id, ann_id=a.ann_id)
            elif x >= W or y >= H or x + w <= 0 or y + h <= 0:
                issue(issues, "bbox_out_of_bounds", "medium",
                      f"{a.source_ref}: box [{x:.1f}, {y:.1f}, {w:.1f}, {h:.1f}] lies entirely outside the "
                      f"{W}x{H} image", contributor=rec.contributor, submission=sub, image_id=rec.image_id,
                      ann_id=a.ann_id, details={"outside": True})
            elif x < -BBOX_TOL or y < -BBOX_TOL or x + w > W + BBOX_TOL or y + h > H + BBOX_TOL:
                over = max(-x, -y, x + w - W, y + h - H)
                issue(issues, "bbox_out_of_bounds", "low" if over < low_px else "medium",
                      f"{a.source_ref}: box [{x:.1f}, {y:.1f}, {w:.1f}, {h:.1f}] exceeds the {W}x{H} image "
                      f"by {over:.1f}px", contributor=rec.contributor, submission=sub, image_id=rec.image_id,
                      ann_id=a.ann_id, details={"overrun_px": round(over, 2)})


def manifest_digest(ds: Dataset, hash_files: bool = True, rehash: bool = False) -> str:
    """Digest binding every image's bytes, identity, annotation source bytes and canonical boxes.

    File hashes computed during loading (``rec.extra["sha256"]``) are reused unless ``rehash`` is set.
    """
    items = []
    for rec in sorted(ds.images, key=lambda r: r.image_id):
        fh = None if rehash else rec.extra.get("sha256")
        if fh is None and hash_files and rec.path is not None:
            try:
                fh = sha256_file(rec.path)
                rec.extra["sha256"] = fh
            except OSError:
                fh = None
        items.append([rec.image_id, rec.contributor, rec.batch, fh, rec.extra.get("label_source_sha256"),
                      rec.extra.get("names_source_sha256"),
                      sorted([[a.label, [fixed(v, 2) for v in a.bbox]] for a in rec.annotations])])
    return digest_json({"version": MANIFEST_VERSION, "categories": ds.categories, "images": items})


def load_image_folder(root: str | Path, limits: Limits | None = None,
                      max_images: int | None = None) -> tuple[list[tuple[str, Path]], dict]:
    """Plain image folder (declared reference set / incoming batch) -> ([(image_id, path)], meta).

    Images come from ``<root>/images`` if present, else ``<root>`` (recursively, symlinks never followed,
    hidden entries ignored); ids are relative POSIX paths. Every image is header-probed and hashed; files that
    cannot be identified, use a disallowed format or exceed the image-size limits are *excluded* and listed in
    ``meta["rejected"]``. At most ``max_images`` (default ``limits.max_shift_images``) are returned; if more
    exist (or the directory walk hit its budget), ``meta["truncated"]`` is True and ``meta["n_found"]`` gives the
    number of image files seen. ``meta`` also carries the optional ``reference.json`` / ``batch.json`` object,
    ``manifest_sha256`` (digest over accepted ``[image_id, file sha256]`` pairs), ``n_images``, ``name``
    (sanitised: no path separators or control characters, at most 64 characters), ``n_rejected`` (the
    ``rejected`` list itself is capped at :data:`~cvia.datasets.common.MAX_ISSUES_PER_CODE` entries) and
    ``n_outside_images_dir`` (image files next to an ``images/`` directory, which are not part of the set).
    Raises ``FileNotFoundError`` if ``root`` is not a directory (a missing reference set must not look empty).
    """
    root = Path(root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"image folder not found: {root}")
    limits = limits or LOCAL_LIMITS
    cap = limits.max_shift_images if max_images is None else int(max_images)
    has_images_dir = (root / "images").is_dir() and not is_link(root / "images")
    base = root / "images" if has_images_dir else root
    index = FileIndex.build(base, walk_budget(limits))
    files = sorted(r for r in index.files if is_image_path(r))
    n_outside = 0
    if has_images_dir:
        outer = FileIndex.build(root, walk_budget(limits))
        n_outside = sum(1 for k in outer.files if is_image_path(k) and k.split("/", 1)[0] != "images")
    meta: dict = {}
    for mf in ("reference.json", "batch.json"):
        p = root / mf
        if p.is_file() and not is_link(p):
            try:
                obj = parse_json_bytes(read_bytes_bounded(p, MAX_SMALL_FILE_BYTES))
                meta = obj if isinstance(obj, dict) else {}
            except (OSError, ValueError):
                meta = {}
            break
    items: list[tuple[str, Path]] = []
    hashes: list[list[str]] = []
    rejected: list[dict] = []
    n_rejected = 0
    for rel in files:
        if len(items) >= cap:
            break
        ins = inspect_image(index.files[rel], want_hash=True)
        code, msg = ins.error_code, ins.error
        if code is None:
            w, h = int(ins.width or 0), int(ins.height or 0)
            if w <= 0 or h <= 0:
                code, msg = "invalid_dimensions", f"invalid dimensions {w}x{h}"
            elif w > limits.max_image_side or h > limits.max_image_side or w * h > limits.max_image_pixels:
                code, msg = "image_too_large", f"{w}x{h} exceeds the configured image-size limit"
        if code is not None:
            n_rejected += 1
            if len(rejected) < MAX_ISSUES_PER_CODE:
                rejected.append({"image_id": rel, "code": code, "message": msg})
            continue
        items.append((rel, Path(index.files[rel])))
        hashes.append([rel, str(ins.sha256)])
    n_found = len(files)
    digest = digest_json(hashes)
    name = clean_contributor(meta.get("name")) or clean_contributor(root.name) or "images"
    meta = {**meta, "manifest_sha256": digest, "n_images": len(items), "name": name, "n_found": n_found,
            "truncated": index.truncated or n_found > len(items) + n_rejected, "rejected": rejected,
            "n_rejected": n_rejected, "n_outside_images_dir": n_outside,
            "skipped_symlinks": list(index.symlinks[:20])}
    return items, meta
