"""YOLO (Darknet / Ultralytics detection) submission adapter.

Accepted layouts (all discovered through one :class:`~cvia.datasets.common.FileIndex` walk)::

    <root>/images/**.jpg + <root>/labels/**.txt            Ultralytics (nested sub-directories allowed)
    <root>/<split>/images/*.jpg + <root>/<split>/labels/*.txt   Roboflow-style split folders
    <root>/**.jpg with <stem>.txt next to each image        Darknet (labels alongside images)
    <root>/*.jpg + <root>/labels/*.txt                      images at the root, labels in labels/

Label lookup for an image (first existing file wins, exact then case-insensitive): the Ultralytics rule
(the *last* ``images`` directory component replaced by ``labels``), then ``labels/<same relative path>`` when
the image is not under an ``images`` directory, then ``<stem>.txt`` alongside the image. If the submission has
any ``images`` directory, image files outside such directories (previews, thumbnails) are ignored and counted
in one info issue.

Class names: ``data.yaml`` / ``dataset.yaml`` / ``data.yml`` (``names`` as flow list, flow map, block map or
block list; ``nc`` cross-checked), else ``classes.txt`` / ``obj.names`` / ``classes.names`` (one per line).
Indices are kept exactly as declared, so a gap in an indexed ``names`` map never shifts classes.

Label lines: ``cls cx cy w h`` (normalised to [0, 1]). A fifth value (e.g. a confidence copied from a
prediction file) is ignored with an info issue; ``cls x1 y1 x2 y2 ...`` (segmentation polygon / oriented box)
is converted to its axis-aligned bounding box with an info issue. Lines whose values are clearly not
normalised (any value outside [-0.5, 1.5], i.e. absolute pixels) are reported and **not** converted, because
the intended box cannot be recovered reliably; values slightly outside [0, 1] are converted and then flagged
by the loader's bounds check. Boxes are converted to absolute pixels with the image's actual header size.
A missing label file or an empty one both mean "no objects" (background image), reported as info.

Each record carries ``extra["names_source"]`` / ``extra["names_source_sha256"]`` (the class-names file that
defined its labels) so the manifest digest binds the index -> name mapping. When the dataset image budget is
exhausted, the label files of the dropped images are not misreported as label files without an image.
"""

from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path

from cvia.core.dataset_model import Annotation, ImageRecord, Submission
from cvia.core.imageio import is_image_path
from cvia.datasets.common import (
    MAX_LABEL_FILE_BYTES,
    MAX_SMALL_FILE_BYTES,
    FileIndex,
    FileTooLarge,
    LoadContext,
    attach_image_file,
    class_name_ok,
    clean_batch,
    clean_contributor,
    is_link,
    issue,
    normalize_class_name,
    parse_names_lines,
    parse_yolo_names_map,
    read_bytes_bounded,
    read_metadata_csv,
)

YAML_NAMES = ("data.yaml", "dataset.yaml", "data.yml")
LIST_NAMES = ("classes.txt", "obj.names", "classes.names")
NOT_LABEL_FILES = {"classes.txt", "readme.txt", "license.txt", "licence.txt", "notes.txt"}
PIXEL_COORD_BOUND = 0.5  # values outside [-0.5, 1.5] are treated as un-normalised (absolute pixels)


def _names_from_index(root: Path, index: FileIndex | None
                      ) -> tuple[dict[int, str] | None, int | None, str | None, str | None]:
    """(names map, declared nc, source file rel, source SHA-256) from the first class-names file that parses."""
    for group, parser in ((YAML_NAMES, "yaml"), (LIST_NAMES, "lines")):
        for n in group:
            if index is not None:
                rel = index.root_file(n)
                path = index.files[rel] if rel else None
            else:
                p = root / n
                rel, path = (n, str(p)) if p.is_file() and not is_link(p) else (None, None)
            if rel is None or path is None:
                continue
            try:
                raw = read_bytes_bounded(path, MAX_SMALL_FILE_BYTES)
            except (OSError, ValueError):
                continue
            text = raw.decode("utf-8-sig", errors="replace")
            if parser == "yaml":
                names, nc = parse_yolo_names_map(text)
            else:
                names, nc = parse_names_lines(text), None
            if names:
                return names, nc, rel, hashlib.sha256(raw).hexdigest()
    return None, None, None, None


def read_names(root: Path, index: FileIndex | None = None) -> list[str] | None:
    """Class names in index order (``None`` if no names file). Gaps in an indexed map are left as ``""``."""
    names = _names_from_index(Path(root), index)[0]
    if not names:
        return None
    return [names.get(i, "") for i in range(max(names) + 1)]


def has_yolo_signals(root: Path) -> bool:
    """Cheap layout test used by format detection: a class-names file or a ``labels`` directory at the root.

    (A ``labels`` directory one level down is *not* enough: a directory holding several submissions would
    match. Split-folder exports such as ``train/labels`` always carry a root ``data.yaml``.)
    """
    root = Path(root)
    if _names_from_index(root, None)[0]:
        return True
    lbl = root / "labels"
    return lbl.is_dir() and not is_link(lbl)


def _dirs(rel: str) -> list[str]:
    return rel.split("/")[:-1]


def _under_images(rel: str) -> bool:
    return any(p.lower() == "images" for p in _dirs(rel))


def _label_candidates(rel: str, has_root_labels: bool) -> list[str]:
    parts = rel.split("/")
    stem_txt = os.path.splitext(parts[-1])[0] + ".txt"
    dirs = parts[:-1]
    cands: list[str] = []
    idx = max((i for i, p in enumerate(dirs) if p.lower() == "images"), default=None)
    if idx is not None:
        d = list(dirs)
        d[idx] = "labels"
        cands.append("/".join(d + [stem_txt]))
    elif has_root_labels:
        cands.append("/".join(["labels"] + dirs + [stem_txt]))
    cands.append("/".join(dirs + [stem_txt]))
    return cands


def _meta_keys(rel: str) -> list[str]:
    keys = [rel]
    dirs = _dirs(rel)
    idx = max((i for i, p in enumerate(dirs) if p.lower() == "images"), default=None)
    if idx is not None:
        keys.append("/".join(rel.split("/")[idx + 1:]))
    keys.append(rel.rsplit("/", 1)[-1])
    return keys


def load_yolo(root: Path, contributor: str, ctx: LoadContext, index: FileIndex,
              default_batch: str | None = None) -> tuple[list[ImageRecord], Submission]:
    """Parse one YOLO submission into image records (inspected: size probed, bytes hashed)."""
    root = Path(root)
    issues = ctx.issues
    subname = root.name
    sub = Submission(contributor=contributor, format="yolo", root=root)
    names, nc, names_src, names_sha = _names_from_index(root, index)
    if names is None:
        issue(issues, "missing_class_names", "high",
              "no data.yaml / classes.txt / obj.names found; class indices cannot be mapped to names",
              contributor=contributor, submission=subname)
        names = {}
    else:
        if nc is not None and nc != len(names):
            issue(issues, "class_count_mismatch", "low", f"{names_src}: nc={nc} but {len(names)} names are listed",
                  contributor=contributor, submission=subname, details={"nc": nc, "n_names": len(names)})
        missing_idx: list[int] = []
        for i in range(max(names) + 1):  # first few undefined indices (the map itself is bounded in size)
            if i not in names:
                missing_idx.append(i)
                if len(missing_idx) >= 50:
                    break
        if missing_idx:
            issue(issues, "class_index_gap", "low", f"{names_src}: no name for class indices {missing_idx[:10]}",
                  contributor=contributor, submission=subname, details={"missing": missing_idx[:50]})
    seen_norm: dict[str, int] = {}
    class_label: dict[int, str] = {}
    for i in sorted(names):
        n = names[i]
        norm = normalize_class_name(n)
        if not class_name_ok(n):
            issue(issues, "malformed_category", "medium",
                  f"{names_src}: class index {i} has an empty or over-long name ({len(n)} characters)",
                  contributor=contributor, submission=subname)
            continue
        if norm in seen_norm:
            issue(issues, "category_name_collision", "medium",
                  f"class name '{n}' is used by indices {seen_norm[norm]} and {i}", contributor=contributor,
                  submission=subname, details={"name": n, "ids": [seen_norm[norm], i]})
        seen_norm.setdefault(norm, i)
        label, mapped = ctx.mapper.map(n)
        if not mapped:
            issue(issues, "unmapped_class_name", "medium", f"class '{n}' (index {i}) is not in the canonical taxonomy",
                  contributor=contributor, submission=subname, details={"raw": n})
        class_label[i] = label
        sub.category_map[str(i)] = label

    meta_rel = index.root_file("metadata.csv")
    try:
        meta_csv = read_metadata_csv(read_bytes_bounded(index.files[meta_rel], ctx.max_json_bytes)) if meta_rel else {}
    except (OSError, ValueError) as e:
        issue(issues, "malformed_metadata_csv", "low", f"metadata.csv unreadable: {e}", contributor=contributor,
              submission=subname)
        meta_csv = {}

    all_images = sorted(r for r in index.files if is_image_path(r))
    if any(_under_images(r) for r in all_images):
        selected = [r for r in all_images if _under_images(r)]
        ignored = [r for r in all_images if not _under_images(r)]
        if ignored:
            issue(issues, "images_outside_images_dir", "info",
                  f"{len(ignored)} image file(s) outside the images/ directories were not treated as samples "
                  f"(e.g. {ignored[0]})", contributor=contributor, submission=subname,
                  details={"count": len(ignored), "examples": ignored[:5]})
    else:
        selected = all_images
    has_root_labels = any(k.split("/", 1)[0].lower() == "labels" and "/" in k for k in index.files)

    label_owner: dict[str, str] = {}
    claimed_by_dropped: set[str] = set()  # label files of images dropped by the image budget (not orphans)
    image_dirs: set[str] = set()
    records: list[ImageRecord] = []
    for rel in selected:
        image_dirs.add(rel.rsplit("/", 1)[0] if "/" in rel else "")
        lbl_rel = None
        for cand in _label_candidates(rel, has_root_labels):
            lbl_rel, _how = index.find(cand)
            if lbl_rel is not None:
                break
        if not ctx.take_image():
            if lbl_rel is not None:
                claimed_by_dropped.add(lbl_rel)
            continue
        side: dict[str, str] = {}
        for key in _meta_keys(rel):
            if key in meta_csv:
                side = meta_csv[key]
                break
        img_contrib = clean_contributor(side.get("contributor")) or contributor
        batch = clean_batch(side.get("batch")) or clean_batch(default_batch)
        rec = ImageRecord(image_id=f"{img_contrib}/{rel}", file_name=rel, path=None, contributor=img_contrib,
                          batch=batch, source_format="yolo",
                          extra={"submission": subname, "names_source": names_src, "names_source_sha256": names_sha})
        attach_image_file(rec, index.files[rel], ctx, subname)
        if lbl_rel is None:
            rec.extra["label_source_sha256"] = None
            issue(issues, "image_without_labels", "info", f"{rel} has no label file (treated as a background image)",
                  contributor=img_contrib, submission=subname, image_id=rec.image_id, details={"label_file": "missing"})
        else:
            if lbl_rel in label_owner:
                issue(issues, "label_file_shared", "medium",
                      f"{lbl_rel} is the label file of both {label_owner[lbl_rel]} and {rel} (same stem)",
                      contributor=img_contrib, submission=subname, image_id=rec.image_id)
            else:
                label_owner[lbl_rel] = rel
            _parse_label_file(index.files[lbl_rel], lbl_rel, rec, class_label, ctx, subname)
        records.append(rec)

    # label files that belong to no image
    for rel in sorted(index.files):
        if not rel.lower().endswith(".txt") or rel in label_owner or rel in claimed_by_dropped:
            continue
        base = rel.rsplit("/", 1)[-1].lower()
        if base in NOT_LABEL_FILES or base.startswith("readme"):
            continue
        parent = rel.rsplit("/", 1)[0] if "/" in rel else ""
        if any(p.lower() == "labels" for p in _dirs(rel)) or parent in image_dirs:
            issue(issues, "label_without_image", "low", f"label file {rel} has no matching image",
                  contributor=contributor, submission=subname, details={"label_file": rel})
    sub.n_images = len(records)
    sub.n_annotations = sum(len(r.annotations) for r in records)
    sub.batches = sorted({r.batch for r in records if r.batch})
    return records, sub


MAX_CLASS_INDEX = 1_000_000


def _parse_class(tok: str) -> int | None:
    """Class index token -> int (integral floats such as ``2.0`` accepted); None if not a plausible index."""
    try:
        v: float | int = int(tok)
    except ValueError:
        try:
            v = float(tok)
        except ValueError:
            return None
        if not (math.isfinite(v) and v.is_integer()):
            return None
    out = int(v)
    return out if abs(out) <= MAX_CLASS_INDEX else None


def _parse_label_file(abs_path: str, rel_lbl: str, rec: ImageRecord, class_label: dict[int, str],
                      ctx: LoadContext, subname: str) -> None:
    issues = ctx.issues
    kw = {"contributor": rec.contributor, "submission": subname, "image_id": rec.image_id}
    try:
        raw = read_bytes_bounded(abs_path, MAX_LABEL_FILE_BYTES)
    except FileTooLarge as e:
        rec.extra["label_source_sha256"] = None
        issue(issues, "label_file_too_large", "medium", f"{rel_lbl}: {e}", **kw)
        return
    except OSError as e:
        rec.extra["label_source_sha256"] = None
        issue(issues, "unreadable_label_file", "medium", f"{rel_lbl}: {e}", **kw)
        return
    rec.extra["label_source"] = rel_lbl
    rec.extra["label_source_sha256"] = hashlib.sha256(raw).hexdigest()
    text = raw.decode("utf-8-sig", errors="replace")
    n_entries = 0
    for ln_no, line in enumerate(text.splitlines(), start=1):
        tok = line.split()
        if not tok:
            continue
        n_entries += 1
        ann_id = f"{rec.image_id}#l{ln_no}"
        ref = f"{rel_lbl}:{ln_no}"
        cls = _parse_class(tok[0])
        try:
            vals = [float(t) for t in tok[1:]]
        except ValueError:
            vals = []
        if cls is None or not vals or not all(math.isfinite(v) for v in vals):
            issue(issues, "malformed_label_line", "medium", f"{ref} is not a valid label line: {line[:60]!r}",
                  ann_id=ann_id, **kw)
            continue
        n = len(vals)
        if n in (4, 5):
            cx, cy, w, h = vals[:4]
            coords = vals[:4]
            if n == 5:
                issue(issues, "extra_label_field_ignored", "info", f"{ref} has a 6th field (ignored)",
                      ann_id=ann_id, **kw)
        elif n >= 6 and n % 2 == 0:
            xs, ys = vals[0::2], vals[1::2]
            cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
            w, h = max(xs) - min(xs), max(ys) - min(ys)
            coords = vals
            issue(issues, "segmentation_converted", "info",
                  f"{ref} polygon with {n // 2} points converted to its bounding box", ann_id=ann_id, **kw)
        else:
            issue(issues, "malformed_label_line", "medium", f"{ref} has {len(tok)} fields (expected 5)",
                  ann_id=ann_id, **kw)
            continue
        if any(v < -PIXEL_COORD_BOUND or v > 1 + PIXEL_COORD_BOUND for v in coords):
            issue(issues, "yolo_coords_not_normalized", "medium",
                  f"{ref} values {[round(v, 3) for v in vals[:4]]} are not normalised to [0, 1] (likely absolute "
                  "pixels); the box was not converted", ann_id=ann_id, details={"values": vals[:8]}, **kw)
            continue
        if cls not in class_label:
            issue(issues, "unknown_category", "medium", f"{ref} class index {cls} is not defined in the names list",
                  ann_id=ann_id, **kw)
            label = f"unknown:{cls}"
        else:
            label = class_label[cls]
        if rec.width is None or rec.height is None:
            continue  # unreadable image: cannot convert to pixels (the image issue is already recorded)
        if not ctx.take_annotation():
            continue
        W, H = rec.width, rec.height
        box = ((cx - w / 2) * W, (cy - h / 2) * H, w * W, h * H)
        rec.annotations.append(Annotation(ann_id=ann_id, image_id=rec.image_id, label=label, raw_label=cls,
                                          bbox=(round(box[0], 3), round(box[1], 3), round(box[2], 3), round(box[3], 3)),
                                          source_ref=ref))
    rec.extra["n_label_entries"] = n_entries
    if n_entries == 0:
        issue(issues, "image_without_labels", "info", f"{rec.file_name}: label file {rel_lbl} is empty "
              "(background image)", details={"label_file": "empty"}, **kw)
