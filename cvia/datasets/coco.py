"""COCO (object detection, ``bbox`` = [x, y, w, h] absolute pixels) submission adapter.

Annotation file discovery (first match wins; further COCO-like JSON files are reported, not merged):
``annotations.json``, ``_annotations.coco.json``, ``instances.json`` at the submission root, then
``instances*.json``, ``annotations/instances*.json`` (so the COCO-2017 layout loads the box annotations, not
``captions_*.json``), other ``annotations/*.json`` and any other root ``*.json`` (except the workbench's own
``submission.json`` / ``taxonomy.json`` / ``reference.json`` / ``batch.json`` / ``manifest.json``) whose first
64 KiB contain an ``"images"`` key.

``file_name`` resolution (all lookups go through the submission's :class:`~cvia.datasets.common.FileIndex`,
so nothing outside the submission root can ever be read): the lexically normalised path relative to the root,
then under ``images/``, then a unique case-insensitive match, then a unique basename match among the
submission's image files (covers the COCO-2017 ``train2017/`` layout). Fallback resolutions are summarised in
one info issue per submission, and a fallback **never** resolves to a file that another image entry of the
same file references exactly: otherwise the annotations of a missing image would be attached to another
image's pixels and show up downstream as label conflicts that the contributor never made. A ``file_name`` that
climbs above the root (``../``) is a high-severity ``unsafe_path`` issue and is never resolved. An *absolute*
``file_name`` (``/data/upload/3/x.jpg``, ``C:\\export\\x.jpg`` - common in Label Studio and script exports) is never
followed either; it may only match a unique same-named image *inside* the submission (reported as an info
resolution); otherwise it is a medium-severity ``unsafe_path`` issue. Either way nothing outside the submission
is ever opened.

Contributor attribution, most specific first: ``images[i].contributor`` (or a ``contributor`` column in
``metadata.csv``) -> the submission's declared contributor (``submission.json``, or the submission's directory
name when it is one of several submissions of a collection) -> ``info.contributor`` of the COCO file (only for a
lone submission that declares nothing: annotation tools write their own name there - e.g. Label Studio - so it
must never merge two contributors' submissions) -> the directory name. Batch: ``images[i].batch_id`` / ``batch``
-> ``metadata.csv`` ``batch`` column (sanitised, at most 128 characters).

Ids must be JSON integers or non-empty strings (integral floats are accepted as integers); anything else is
reported as a malformed entry instead of crashing the loader. Non-finite numbers (``NaN`` / ``Infinity``, which
Python-written JSON may contain) are rejected per field: a box containing one is ``bbox_malformed``.
"""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

from cvia.core.dataset_model import Annotation, ImageRecord, Submission
from cvia.core.imageio import is_image_path
from cvia.datasets.common import (
    MAX_CLASS_NAME_CHARS,
    MAX_FILE_NAME_CHARS,
    FileIndex,
    FileTooLarge,
    LoadContext,
    attach_image_file,
    class_name_ok,
    clean_batch,
    clean_contributor,
    finite_number,
    id_key,
    issue,
    normalize_class_name,
    normalize_rel_path,
    parse_json_bytes,
    read_bytes_bounded,
    read_metadata_csv,
)

SKIP_JSON = {"submission.json", "taxonomy.json", "reference.json", "batch.json", "manifest.json"}
PREFERRED_NAMES = ("annotations.json", "_annotations.coco.json", "instances.json")
_PEEK_BYTES = 64 * 1024


def _looks_like_coco(path: str) -> bool:
    try:
        with open(path, "rb") as f:
            head = f.read(_PEEK_BYTES)
    except OSError:
        return False
    text = head.decode("utf-8-sig", errors="ignore").lstrip()
    if not text.startswith("{"):
        return False
    return '"images"' in text or ('"annotations"' in text and '"categories"' in text)


def _root_json(root: Path, index: FileIndex | None) -> list[str]:
    """Relative POSIX paths of ``*.json`` files at the root and in ``annotations/`` (sorted)."""
    if index is not None:
        return sorted(k for k in index.files if k.lower().endswith(".json")
                      and (k.count("/") == 0 or (k.count("/") == 1 and k.split("/")[0].lower() == "annotations")))
    out: list[str] = []
    for sub in ("", "annotations"):
        d = root / sub if sub else root
        try:
            with os.scandir(d) as it:
                for e in it:
                    if e.name.lower().endswith(".json") and not e.name.startswith(".") and \
                            e.is_file(follow_symlinks=False) and not e.is_symlink():
                        out.append(f"{sub}/{e.name}" if sub else e.name)
        except OSError:
            continue
    return sorted(out)


def find_annotation_files(root: Path, index: FileIndex | None = None) -> list[Path]:
    """All COCO-like annotation JSON files of a submission, in priority order (see module docstring)."""
    root = Path(root)
    rels = _root_json(root, index)
    lower = {r.lower(): r for r in rels}
    ordered: list[str] = [lower[n] for n in PREFERRED_NAMES if n in lower]
    ordered += [r for r in rels if "/" not in r and r.lower().startswith("instances") and r not in ordered]
    # COCO-2017 layout: annotations/instances_*.json (boxes) before captions_* / person_keypoints_* files
    ordered += [r for r in rels if r.lower().startswith("annotations/instances") and r not in ordered]
    ordered += [r for r in rels if r.lower().startswith("annotations/") and r not in ordered]
    ordered += [r for r in rels if "/" not in r and r.lower() not in SKIP_JSON and r not in ordered]
    out: list[Path] = []
    for r in ordered:
        p = root.joinpath(*r.split("/"))
        if r.lower() in PREFERRED_NAMES or _looks_like_coco(str(p)):
            out.append(p)
    return out


def find_annotation_file(root: Path, index: FileIndex | None = None) -> Path | None:
    files = find_annotation_files(root, index)
    return files[0] if files else None


def load_coco(root: Path, contributor: str, ctx: LoadContext, index: FileIndex, *, declared: bool = False,
              default_batch: str | None = None) -> tuple[list[ImageRecord], Submission]:
    """Parse one COCO submission into image records (inspected: size probed, bytes hashed)."""
    root = Path(root)
    issues = ctx.issues
    subname = root.name
    sub = Submission(contributor=contributor, format="coco", root=root)
    ann_files = find_annotation_files(root, index)
    if not ann_files:
        issue(issues, "missing_annotation_file", "high", "no COCO annotation JSON found", contributor=contributor,
              submission=subname)
        return [], sub
    ann_path = ann_files[0]
    ann_rel = ann_path.relative_to(root).as_posix()
    if len(ann_files) > 1:
        extra = [p.relative_to(root).as_posix() for p in ann_files[1:]]
        issue(issues, "multiple_annotation_files", "low",
              f"{len(ann_files)} COCO annotation files found; only {ann_rel} was loaded, ignored: {', '.join(extra[:5])}",
              contributor=contributor, submission=subname, details={"loaded": ann_rel, "ignored": extra})
    try:
        raw = read_bytes_bounded(ann_path, ctx.max_json_bytes)
    except FileTooLarge as e:
        issue(issues, "annotation_file_too_large", "high", f"{ann_rel}: {e}", contributor=contributor,
              submission=subname)
        return [], sub
    except OSError as e:
        issue(issues, "malformed_annotation_file", "high", f"cannot read {ann_rel}: {e}", contributor=contributor,
              submission=subname)
        return [], sub
    src_sha = hashlib.sha256(raw).hexdigest()
    try:
        data = parse_json_bytes(raw)
    except ValueError as e:
        issue(issues, "malformed_annotation_file", "high", f"cannot parse {ann_rel}: {e}", contributor=contributor,
              submission=subname)
        return [], sub
    del raw
    if not isinstance(data, dict) or not isinstance(data.get("images"), list):
        issue(issues, "malformed_annotation_file", "high", f"{ann_rel} lacks an 'images' list",
              contributor=contributor, submission=subname)
        return [], sub
    info = data.get("info") if isinstance(data.get("info"), dict) else {}
    if not declared:
        contributor = clean_contributor(info.get("contributor")) or contributor
    sub.contributor = contributor
    meta_rel = index.root_file("metadata.csv")
    try:
        meta_csv = read_metadata_csv(read_bytes_bounded(index.files[meta_rel], ctx.max_json_bytes)) if meta_rel else {}
    except (OSError, ValueError) as e:
        issue(issues, "malformed_metadata_csv", "low", f"metadata.csv unreadable: {e}", contributor=contributor,
              submission=subname)
        meta_csv = {}

    # ------------------------------------------------------------------ categories
    cat_label: dict[int | str, str] = {}
    seen_names: dict[str, int | str] = {}
    cats = data.get("categories")
    if cats is not None and not isinstance(cats, list):
        issue(issues, "malformed_annotation_file", "medium", f"{ann_rel}: 'categories' is not a list",
              contributor=contributor, submission=subname)
        cats = []
    for c in cats or []:
        cid = id_key(c.get("id")) if isinstance(c, dict) else None
        cname = c.get("name") if isinstance(c, dict) else None
        if cid is None or not class_name_ok(cname):
            issue(issues, "malformed_category", "medium",
                  f"malformed category entry {c!r:.80} (needs an id and a name of 1-{MAX_CLASS_NAME_CHARS} "
                  "characters)", contributor=contributor, submission=subname)
            continue
        cname = str(cname)
        if cid in cat_label:
            issue(issues, "duplicate_category_id", "medium",
                  f"category id {cid} defined twice; the first definition ('{cat_label[cid]}') is used",
                  contributor=contributor, submission=subname)
            continue
        norm = normalize_class_name(cname)
        if norm in seen_names and seen_names[norm] != cid:
            issue(issues, "category_name_collision", "medium",
                  f"class name '{cname}' is used by category ids {seen_names[norm]} and {cid}",
                  contributor=contributor, submission=subname, details={"name": cname, "ids": [seen_names[norm], cid]})
        seen_names.setdefault(norm, cid)
        label, mapped = ctx.mapper.map(cname)
        if not mapped:
            issue(issues, "unmapped_class_name", "medium",
                  f"class '{cname}' (id {cid}) is not in the canonical taxonomy", contributor=contributor,
                  submission=subname, details={"raw": cname})
        cat_label[cid] = label
        sub.category_map[str(cid)] = label

    # ------------------------------------------------------------------ images
    records: dict[int | str, ImageRecord] = {}
    dropped_ids: set[int | str] = set()
    used_files: dict[str, int | str] = {}
    resolved_by: dict[str, list[str]] = {}
    # files referenced verbatim by some image entry: fallback resolutions must never redirect to them
    exact_refs: set[str] = set()
    for im in data["images"]:
        fn = im.get("file_name") if isinstance(im, dict) else None
        if isinstance(fn, str) and len(fn) <= MAX_FILE_NAME_CHARS:
            r = normalize_rel_path(fn.strip())
            if r is not None and r in index.files:
                exact_refs.add(r)
    for im in data["images"]:
        iid = id_key(im.get("id")) if isinstance(im, dict) else None
        fn_raw = im.get("file_name") if isinstance(im, dict) else None
        if iid is None or not isinstance(fn_raw, str) or not fn_raw.strip() or len(fn_raw) > MAX_FILE_NAME_CHARS:
            issue(issues, "malformed_image_entry", "medium",
                  f"malformed image entry {im!r:.80} (needs an id and a file_name of at most "
                  f"{MAX_FILE_NAME_CHARS} characters)", contributor=contributor, submission=subname)
            continue
        if iid in records or iid in dropped_ids:
            first = records[iid].file_name if iid in records else "?"
            issue(issues, "duplicate_image_id", "medium",
                  f"image id {iid} appears twice ({first!r} and {fn_raw!r}); annotations referencing it are "
                  "attributed to the first entry", contributor=contributor, submission=subname,
                  details={"image_id": iid, "file_names": [first, fn_raw]})
            continue
        if not ctx.take_image():
            dropped_ids.add(iid)
            continue
        rel = normalize_rel_path(fn_raw.strip())
        abs_base = _absolute_basename(fn_raw.strip()) if rel is None else None
        actual: str | None = None
        how = ""
        blocked: str | None = None
        if rel is not None:
            actual, how, blocked = _resolve(rel, index, exact_refs)
        elif abs_base is not None:  # absolute path from the exporting machine: only a unique in-root image may match
            hits = index.by_basename(abs_base)
            if len(hits) == 1 and hits[0] not in exact_refs:
                actual, how = hits[0], "basename of an absolute path"
            elif len(hits) == 1:
                blocked = hits[0]
        file_name = actual or (rel if rel is not None else fn_raw.replace("\\", "/").lstrip("/"))
        side = meta_csv.get(file_name) or (meta_csv.get(rel) if rel else None) or \
            meta_csv.get(file_name.rsplit("/", 1)[-1]) or {}
        img_contrib = clean_contributor(im.get("contributor")) or clean_contributor(side.get("contributor")) \
            or contributor
        batch = clean_batch(im.get("batch_id")) or clean_batch(im.get("batch")) or clean_batch(side.get("batch")) \
            or clean_batch(default_batch)
        rec = ImageRecord(
            image_id=f"{img_contrib}/{file_name}", file_name=file_name, path=None, contributor=img_contrib,
            batch=batch, source_format="coco",
            declared_width=_int_or_none(im.get("width")), declared_height=_int_or_none(im.get("height")),
            extra={"coco_id": iid, "submission": subname, "label_source": ann_rel,
                   "label_source_sha256": src_sha, "n_label_entries": 0},
        )
        if rel is None and actual is None:
            rec.readable = False
            rec.extra["declared_file_name"] = fn_raw
            if abs_base is None:
                issue(issues, "unsafe_path", "high",
                      f"file_name {fn_raw!r} escapes the submission root ('..' above the root or a malformed path); "
                      "it was not read", contributor=img_contrib, submission=subname, image_id=rec.image_id)
            else:
                why = (f"a same-named image, {blocked}, is referenced verbatim by another entry" if blocked
                       else "no unique same-named image exists inside the submission")
                issue(issues, "unsafe_path", "medium",
                      f"file_name {fn_raw!r} is an absolute path outside the submission; it was not followed and "
                      f"{why}", contributor=img_contrib, submission=subname, image_id=rec.image_id,
                      details={"absolute": True})
        elif actual is None:
            rec.readable = False
            symlinked = index.is_symlink(rel) or index.is_symlink("images/" + rel)
            if symlinked:
                issue(issues, "unsafe_path", "high", f"{fn_raw!r} is a symbolic link; links are never followed",
                      contributor=img_contrib, submission=subname, image_id=rec.image_id)
            else:
                amb = index.by_basename(rel.rsplit("/", 1)[-1])
                if blocked is not None:
                    note = (f" (a same-named file, {blocked}, exists but is referenced verbatim by another image "
                            "entry, so it was not substituted)")
                elif len(amb) > 1:
                    note = f" ({len(amb)} files share its basename)"
                else:
                    note = ""
                issue(issues, "missing_file", "medium", f"referenced image file not found: {fn_raw}{note}",
                      contributor=img_contrib, submission=subname, image_id=rec.image_id,
                      details={"not_substituted": blocked} if blocked is not None else {})
        else:
            if actual != rel:
                rec.extra["declared_file_name"] = fn_raw
                resolved_by.setdefault(how, []).append(fn_raw)
            if actual in used_files:
                issue(issues, "duplicate_file_reference", "medium",
                      f"{actual} is referenced by image ids {used_files[actual]} and {iid}; each entry carries its "
                      "own annotations", contributor=img_contrib, submission=subname, image_id=rec.image_id)
            else:
                used_files[actual] = iid
            if not is_image_path(actual):
                rec.readable = False
                issue(issues, "not_an_image_file", "medium", f"{actual} does not have an image file extension",
                      contributor=img_contrib, submission=subname, image_id=rec.image_id)
            else:
                attach_image_file(rec, index.files[actual], ctx, subname)
        records[iid] = rec
    for how, names in sorted(resolved_by.items()):
        issue(issues, "file_name_resolved", "info",
              f"{len(names)} file_name value(s) resolved by {how} (e.g. {names[0]!r}); image ids use the actual "
              "path inside the submission", contributor=contributor, submission=subname,
              details={"method": how, "count": len(names), "examples": names[:5]})

    # ------------------------------------------------------------------ annotations
    anns = data.get("annotations")
    if anns is not None and not isinstance(anns, list):
        issue(issues, "malformed_annotation_file", "medium", f"{ann_rel}: 'annotations' is not a list",
              contributor=contributor, submission=subname)
        anns = []
    seen_ann: set[int | str] = set()
    for k, a in enumerate(anns or []):
        if not isinstance(a, dict):
            issue(issues, "malformed_annotation", "medium", f"annotation entry #{k} is not an object",
                  contributor=contributor, submission=subname)
            continue
        img_key = id_key(a.get("image_id"))
        if img_key in dropped_ids:
            continue
        aid_raw = a.get("id")
        aid = id_key(aid_raw)
        rec = records.get(img_key) if img_key is not None else None
        if rec is None:
            issue(issues, "annotation_orphan", "medium",
                  f"annotation {aid_raw!r:.40} references unknown image_id {a.get('image_id')!r:.40}",
                  contributor=contributor, submission=subname, details={"annotation_id": str(aid_raw)[:40]})
            continue
        rec.extra["n_label_entries"] += 1
        if aid is None:
            ann_id = f"{rec.image_id}#n{k}"
        elif aid in seen_ann:
            ann_id = f"{rec.image_id}#a{aid}.{k}"
            issue(issues, "duplicate_annotation_id", "low", f"annotation id {aid} appears more than once",
                  contributor=rec.contributor, submission=subname, image_id=rec.image_id, ann_id=ann_id)
        else:
            ann_id = f"{rec.image_id}#a{aid}"
        if aid is not None:
            seen_ann.add(aid)
        bbox = a.get("bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4 or not all(finite_number(v) for v in bbox):
            issue(issues, "bbox_malformed", "medium", f"annotation {aid_raw!r:.40} has malformed bbox {bbox!r:.60}",
                  contributor=rec.contributor, submission=subname, image_id=rec.image_id, ann_id=ann_id)
            continue
        cid_raw = a.get("category_id")
        cid = id_key(cid_raw)
        if cid is None or cid not in cat_label:
            issue(issues, "unknown_category", "medium",
                  f"annotation {aid_raw!r:.40} uses undefined category_id {cid_raw!r:.40}",
                  contributor=rec.contributor, submission=subname, image_id=rec.image_id, ann_id=ann_id)
            label = f"unknown:{str(cid_raw)[:40]}" if cid is not None else "unknown:invalid"
        else:
            label = cat_label[cid]
        if not ctx.take_annotation():
            continue
        rec.annotations.append(Annotation(
            ann_id=ann_id, image_id=rec.image_id, label=label,
            raw_label=cid,
            bbox=(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])),
            source_ref=f"{ann_rel}#id={str(aid_raw)[:64]}"))
    out = list(records.values())
    sub.n_images = len(out)
    sub.n_annotations = sum(len(r.annotations) for r in out)
    sub.batches = sorted({r.batch for r in out if r.batch})
    return out, sub


def _absolute_basename(raw: str) -> str | None:
    """Basename of an absolute / drive-qualified / UNC ``file_name`` (None for relative or unusable names)."""
    s = raw.replace("\\", "/")
    if not (s.startswith("/") or (len(s) > 1 and s[1] == ":")) or "\x00" in s:
        return None
    base = s.rstrip("/").rsplit("/", 1)[-1]
    if len(base) > 1 and base[1] == ":":  # "C:name.jpg"
        base = base[2:]
    return base if base not in ("", ".", "..") else None


def _resolve(rel: str, index: FileIndex, exact_refs: set[str]) -> tuple[str | None, str, str | None]:
    """Resolve a normalised ``file_name`` inside the submission: ``(actual rel | None, method, blocked)``.

    Exact match first; then, in order, a unique case-insensitive match, the path under ``images/`` and a unique
    basename among image files. A fallback candidate that another entry references verbatim is skipped (and
    returned as ``blocked`` when nothing else matches), so one entry's annotations are never attached to
    another entry's file by a guess.
    """
    if rel in index.files:
        return rel, "exact", None
    candidates: list[tuple[str, str]] = []
    hit, _how = index.find(rel)
    if hit is not None:
        candidates.append((hit, "case-insensitive match"))
    hit, _how = index.find("images/" + rel)
    if hit is not None:
        candidates.append((hit, "images/ prefix"))
    hits = index.by_basename(rel.rsplit("/", 1)[-1])
    if len(hits) == 1:
        candidates.append((hits[0], "unique basename"))
    blocked: str | None = None
    for cand, how in candidates:
        if cand in exact_refs:
            blocked = blocked or cand
            continue
        return cand, how, None
    return None, "", blocked


_MAX_DECLARED_SIDE = 2**31 - 1


def _int_or_none(v: object) -> int | None:
    """Declared image side as int (JSON int, integral float or digit string); None if absent or absurd."""
    out = _parse_declared(v)
    return out if out is not None and abs(out) <= _MAX_DECLARED_SIDE else None


def _parse_declared(v: object) -> int | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, float) and v.is_integer():
        return int(v)
    if isinstance(v, str) and re.fullmatch(r"[0-9]{1,10}", v.strip()):  # not str.isdigit(): accepts "²"
        return int(v.strip())
    return None
