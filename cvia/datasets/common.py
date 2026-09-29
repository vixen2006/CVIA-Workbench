"""Shared helpers for the COCO / YOLO dataset adapters.

Design notes (these properties are relied on by the adapters and documented for evaluators):

* **One directory walk per submission** (:class:`FileIndex`). Every file a submission references is looked up
  in an index built by walking the submission root once with ``os.scandir``. Symbolic links and Windows
  junctions are *never followed* and never indexed (they are listed in :attr:`FileIndex.symlinks`), hidden
  entries (name starting with ``.``) and ``__MACOSX`` folders are ignored, and index keys are relative POSIX
  paths. Because nothing outside the walk can be found, a ``file_name`` such as ``../../etc/x.jpg`` can never
  cause a read outside the submission root, and image ids never contain OS-specific separators. The walk is
  bounded (``max_files`` files and as many directories) and deterministic (entries sorted by name). Only
  regular files are indexed, so a FIFO or device node can never block or feed the loader.
* **One open per image** (:func:`inspect_image`). The header is probed (dimensions, container, EXIF
  orientation; no pixel decode) and the file bytes are SHA-256 hashed from the same file handle.
* **Bounded parsing.** JSON / CSV / label files are read with explicit byte ceilings derived from the active
  :class:`~cvia.config.Limits` (:func:`json_budget`), so a hostile annotation file cannot exhaust memory on a
  512 MB host. Image and annotation counts are budgeted in :class:`LoadContext` *while* parsing.
* **Class mapping by normalised name** (:class:`ClassMapper`): case-folded, whitespace/hyphen -> ``_``;
  optional aliases from ``taxonomy.json``. Without a declared taxonomy the canonical classes are *learned*
  as the union of submitted names, which cannot unify synonyms (``car`` vs ``vehicle``) — the loader reports
  this as an info issue.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import re
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from cvia.config import Limits
from cvia.core.dataset_model import ImageRecord, ValidationIssue
from cvia.core.imageio import ImageLoadError, is_image_path, probe_image

MAX_JSON_BYTES = 256 * 1024 * 1024  # absolute ceiling for any annotation/metadata JSON
MIN_JSON_BYTES = 4 * 1024 * 1024
JSON_BYTES_PER_IMAGE = 16 * 1024  # ~3x the density of COCO val2017 instances (with polygons)
MAX_LABEL_FILE_BYTES = 4 * 1024 * 1024  # one YOLO label file (~100k lines)
MAX_SMALL_FILE_BYTES = 1024 * 1024  # submission.json, data.yaml, classes.txt, taxonomy.json
ANNOTATIONS_PER_IMAGE_BUDGET = 200  # dataset-wide annotation budget = this x max_images_per_dataset
FILES_PER_IMAGE_BUDGET = 4  # directory walk budget = this x max_images_per_dataset (+ member limit)
MAX_CLASS_NAME_CHARS = 128  # longer class names are reported as malformed (they end up in every report row)
MAX_FILE_NAME_CHARS = 1024  # longer declared file names are reported as malformed entries
MAX_BATCH_CHARS = 128

_HASH_CHUNK = 1024 * 1024


def json_budget(limits: Limits) -> int:
    """Largest annotation/metadata JSON (bytes) accepted under ``limits``."""
    return int(max(MIN_JSON_BYTES, min(MAX_JSON_BYTES, JSON_BYTES_PER_IMAGE * limits.max_images_per_dataset)))


def walk_budget(limits: Limits) -> int:
    """Maximum number of files indexed in one submission directory under ``limits``."""
    return int(max(limits.max_archive_members, FILES_PER_IMAGE_BUDGET * limits.max_images_per_dataset))


# --------------------------------------------------------------------------------------------- names


def normalize_class_name(name: object) -> str:
    """Canonical comparison form of a class name: trimmed, case-folded, runs of spaces/hyphens -> ``_``."""
    s = str(name).strip().casefold()
    s = re.sub(r"[\s\-]+", "_", s)
    return s


_CONTRIB_BAD = re.compile(r"[\x00-\x1f\x7f/\\]+")


def clean_contributor(value: object) -> str | None:
    """Sanitise a contributor identifier taken from submitted metadata (None if empty/unusable).

    Path separators and control characters are replaced (image ids are ``<contributor>/<file>``), whitespace
    is collapsed, names made only of dots are neutralised and the result is truncated to 64 characters.
    """
    if value is None or isinstance(value, bool) or not isinstance(value, (str, int)):
        return None
    s = re.sub(r"\s+", " ", str(value)).strip()
    s = _CONTRIB_BAD.sub("_", s)
    if s and set(s) == {"."}:
        s = "_" * len(s)
    return s[:64] or None


def is_link(path: str | Path) -> bool:
    """True for a symbolic link or a Windows junction (neither is ever followed by the loader)."""
    isjunction = getattr(os.path, "isjunction", None)  # Python >= 3.12
    return os.path.islink(path) or (isjunction is not None and bool(isjunction(path)))


def clean_batch(value: object) -> str | None:
    """Sanitise a batch identifier from submitted metadata: str/int only, control characters removed, whitespace
    collapsed, at most :data:`MAX_BATCH_CHARS` characters (None if empty/unusable)."""
    if value is None or isinstance(value, bool) or not isinstance(value, (str, int)):
        return None
    s = re.sub(r"[\x00-\x1f\x7f]+", " ", str(value))
    s = re.sub(r"\s+", " ", s).strip()
    return s[:MAX_BATCH_CHARS] or None


def class_name_ok(name: object) -> bool:
    """A usable class name: a string that is non-empty after normalisation and not absurdly long."""
    return isinstance(name, str) and bool(normalize_class_name(name)) and len(name) <= MAX_CLASS_NAME_CHARS


def normalize_rel_path(raw: object) -> str | None:
    """Lexically normalise a submitted relative path to POSIX form; None if unsafe or empty.

    Rejects absolute paths, drive-qualified / UNC paths, NUL bytes and any path that climbs above its root
    (``a/../../x``). ``\\`` is treated as a separator, ``.`` and empty components are dropped and ``a/../b``
    collapses to ``b``.
    """
    if not isinstance(raw, str) or not raw or "\x00" in raw:
        return None
    s = raw.replace("\\", "/")
    if s.startswith("/") or (len(s) > 1 and s[1] == ":"):
        return None
    out: list[str] = []
    for part in s.split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            if not out:
                return None
            out.pop()
            continue
        out.append(part)
    return "/".join(out) or None


# --------------------------------------------------------------------------------------------- file index


@dataclass
class FileIndex:
    """Regular files under ``root`` keyed by relative POSIX path (see module docstring)."""

    root: Path
    files: dict[str, str] = field(default_factory=dict)  # rel posix -> absolute OS path
    symlinks: list[str] = field(default_factory=list)
    unsupported_names: list[str] = field(default_factory=list)  # names containing '\' (legal on POSIX only)
    unreadable_dirs: list[str] = field(default_factory=list)
    truncated: bool = False  # the file or directory budget was exhausted (the index is incomplete)
    _lower: dict[str, list[str]] | None = field(default=None, repr=False)
    _by_name: dict[str, list[str]] | None = field(default=None, repr=False)

    @classmethod
    def build(cls, root: Path, max_files: int, max_dirs: int | None = None) -> FileIndex:
        idx = cls(root=Path(root))
        dir_budget = max_files if max_dirs is None else max_dirs
        queue: deque[tuple[str, str]] = deque([("", str(root))])
        while queue:
            rel_dir, abs_dir = queue.popleft()
            try:
                with os.scandir(abs_dir) as it:
                    entries = sorted(it, key=lambda e: e.name)
            except OSError:
                idx.unreadable_dirs.append(rel_dir or ".")
                continue
            for e in entries:
                name = e.name
                if name.startswith(".") or name == "__MACOSX":
                    continue
                rel = f"{rel_dir}/{name}" if rel_dir else name
                if "\\" in name:
                    idx.unsupported_names.append(rel)  # would be ambiguous with a path separator in ids
                    continue
                try:
                    is_junction = getattr(e, "is_junction", None)
                    if e.is_symlink() or (is_junction is not None and is_junction()):
                        idx.symlinks.append(rel)
                        continue
                    if e.is_dir(follow_symlinks=False):
                        if dir_budget <= 0:
                            idx.truncated = True
                            return idx
                        dir_budget -= 1
                        queue.append((rel, e.path))
                    elif e.is_file(follow_symlinks=False):
                        if len(idx.files) >= max_files:
                            idx.truncated = True
                            return idx
                        idx.files[rel] = e.path
                except OSError:
                    continue
        return idx

    def get(self, rel: str) -> str | None:
        return self.files.get(rel)

    def find(self, rel: str) -> tuple[str | None, str]:
        """Exact lookup, then case-insensitive lookup if unique. Returns (actual rel, "exact"|"case"|"")."""
        if rel in self.files:
            return rel, "exact"
        if self._lower is None:
            lower: dict[str, list[str]] = {}
            for k in self.files:
                lower.setdefault(k.casefold(), []).append(k)
            self._lower = lower
        hits = self._lower.get(rel.casefold(), [])
        if len(hits) == 1:
            return hits[0], "case"
        return None, ""

    def by_basename(self, name: str) -> list[str]:
        """All indexed *image* files with this basename (case-insensitive)."""
        if self._by_name is None:
            by: dict[str, list[str]] = {}
            for k in self.files:
                if is_image_path(k):
                    by.setdefault(k.rsplit("/", 1)[-1].casefold(), []).append(k)
            self._by_name = by
        return self._by_name.get(name.casefold(), [])

    def is_symlink(self, rel: str) -> bool:
        return rel in self.symlinks or any(rel.startswith(s + "/") for s in self.symlinks)

    def root_file(self, *names: str) -> str | None:
        """First existing top-level file among ``names`` (case-insensitive)."""
        for n in names:
            actual, _how = self.find(n)
            if actual is not None and "/" not in actual:
                return actual
        return None


# --------------------------------------------------------------------------------------------- class mapping


class ClassMapper:
    """Maps submitted class names to canonical labels by normalised name (see module docstring)."""

    def __init__(self, taxonomy: list[str] | None, aliases: dict[str, str] | None = None):
        self.declared = taxonomy is not None
        self.order: list[str] = []
        self._map: dict[str, str] = {}
        for c in taxonomy or []:
            n = normalize_class_name(c)
            if n and n not in self._map:
                self._map[n] = n
                self.order.append(n)
        for alias, target in (aliases or {}).items():
            a, t = normalize_class_name(alias), normalize_class_name(target)
            if a and t in self._map and a not in self._map:
                self._map[a] = t

    def map(self, raw: object) -> tuple[str, bool]:
        """(canonical label, mapped). Unmapped names return their normalised form and ``False``."""
        norm = normalize_class_name(raw)
        hit = self._map.get(norm)
        if hit is not None:
            return hit, True
        if not self.declared and norm:
            self._map[norm] = norm
            self.order.append(norm)
            return norm, True
        return norm, False


# --------------------------------------------------------------------------------------------- load context


@dataclass
class LoadContext:
    """Mutable state shared by the adapters while one collection is loaded."""

    limits: Limits
    mapper: ClassMapper
    issues: list[ValidationIssue]
    hash_files: bool = True
    images_left: int = 0
    annotations_left: int = 0
    dropped_images: int = 0
    dropped_annotations: int = 0

    @classmethod
    def create(cls, limits: Limits, mapper: ClassMapper, issues: list[ValidationIssue],
               hash_files: bool = True) -> LoadContext:
        return cls(limits=limits, mapper=mapper, issues=issues, hash_files=hash_files,
                   images_left=limits.max_images_per_dataset,
                   annotations_left=ANNOTATIONS_PER_IMAGE_BUDGET * limits.max_images_per_dataset)

    @property
    def max_json_bytes(self) -> int:
        return json_budget(self.limits)

    def take_image(self) -> bool:
        if self.images_left <= 0:
            self.dropped_images += 1
            return False
        self.images_left -= 1
        return True

    def take_annotation(self) -> bool:
        if self.annotations_left <= 0:
            self.dropped_annotations += 1
            return False
        self.annotations_left -= 1
        return True


# --------------------------------------------------------------------------------------------- image inspection


@dataclass
class ImageInspection:
    width: int | None = None
    height: int | None = None
    format: str | None = None
    orientation: int | None = None
    sha256: str | None = None
    size_bytes: int = 0
    error_code: str | None = None
    error: str | None = None


def inspect_image(path: str | Path, want_hash: bool = True) -> ImageInspection:
    """Probe the header and (optionally) SHA-256 the bytes of one image using a single open."""
    out = ImageInspection()
    try:
        with open(path, "rb") as f:
            out.size_bytes = os.fstat(f.fileno()).st_size
            if out.size_bytes == 0:
                out.error_code, out.error = "empty_file", "file is empty (0 bytes)"
            else:
                try:
                    hdr = probe_image(f)
                    out.width, out.height, out.format, out.orientation = hdr.width, hdr.height, hdr.format, hdr.orientation
                except ImageLoadError as e:
                    out.error_code, out.error = e.code, str(e)
            if want_hash:
                f.seek(0)
                h = hashlib.sha256()
                while True:
                    chunk = f.read(_HASH_CHUNK)
                    if not chunk:
                        break
                    h.update(chunk)
                out.sha256 = h.hexdigest()
    except OSError as e:
        out.error_code, out.error = "unreadable_file", f"cannot read file: {e}"
    return out


_ERROR_SEVERITY = {"decompression_bomb": "high"}


def attach_image_file(rec: ImageRecord, abs_path: str, ctx: LoadContext, submission: str) -> None:
    """Point ``rec`` at ``abs_path``, inspect it, apply size limits and record image-level issues."""
    rec.path = Path(abs_path)
    ins = inspect_image(abs_path, ctx.hash_files)
    if ins.sha256 is not None:
        rec.extra["sha256"] = ins.sha256
    rec.extra["size_bytes"] = ins.size_bytes
    if ins.error_code is not None:
        rec.readable = False
        issue(ctx.issues, ins.error_code, _ERROR_SEVERITY.get(ins.error_code, "medium"),
              f"{rec.file_name}: {ins.error}", contributor=rec.contributor, submission=submission,
              image_id=rec.image_id)
        return
    rec.width, rec.height = ins.width, ins.height
    rec.extra["format"] = ins.format
    w, h = int(ins.width or 0), int(ins.height or 0)
    lim = ctx.limits
    if w <= 0 or h <= 0:
        rec.readable = False
        issue(ctx.issues, "invalid_dimensions", "medium", f"{rec.file_name}: invalid dimensions {w}x{h}",
              contributor=rec.contributor, submission=submission, image_id=rec.image_id)
    elif w > lim.max_image_side or h > lim.max_image_side or w * h > lim.max_image_pixels:
        rec.readable = False
        issue(ctx.issues, "image_too_large", "medium",
              f"{rec.file_name}: {w}x{h} exceeds the configured limit ({lim.max_image_side}px side, "
              f"{lim.max_image_pixels} pixels); the image is excluded from pixel analysis",
              contributor=rec.contributor, submission=submission, image_id=rec.image_id,
              details={"width": w, "height": h})
    if ins.orientation is not None:
        rec.extra["exif_orientation"] = ins.orientation
        issue(ctx.issues, "exif_orientation", "info",
              f"{rec.file_name}: EXIF orientation {ins.orientation} (viewers rotate this image); boxes are "
              "interpreted in stored pixel order", contributor=rec.contributor, submission=submission,
              image_id=rec.image_id, details={"orientation": ins.orientation})


# --------------------------------------------------------------------------------------------- bounded readers


class FileTooLarge(ValueError):
    pass


def read_bytes_bounded(path: str | Path, max_bytes: int) -> bytes:
    """Read a whole file, refusing (``FileTooLarge``) if it is larger than ``max_bytes``."""
    with open(path, "rb") as f:
        size = os.fstat(f.fileno()).st_size
        if size > max_bytes:
            raise FileTooLarge(f"{Path(str(path)).name} is {size} bytes (limit {max_bytes})")
        # read(n) pre-allocates n bytes: ask for the stat size (+1 to detect a file growing under us), never
        # for the ceiling itself.
        data = f.read(size + 1)
    if len(data) > max_bytes:
        raise FileTooLarge(f"{Path(str(path)).name} exceeds {max_bytes} bytes")
    return data


def parse_json_bytes(data: bytes) -> object:
    """JSON parse of UTF-8 bytes (optional BOM). Raises ``ValueError`` for any decode/parse failure.

    ``NaN`` / ``Infinity`` literals (emitted by Python's ``json.dump``) are accepted here so that one bad value
    does not invalidate a whole annotation file; every numeric field is validated individually
    (:func:`finite_number`, :func:`id_key`), so non-finite values are reported per entry.
    """
    try:
        text = data.decode("utf-8-sig")
        return json.loads(text)
    except (UnicodeDecodeError, RecursionError) as e:
        raise ValueError(str(e) or type(e).__name__) from e


def read_json(path: Path, max_bytes: int = MAX_JSON_BYTES) -> object:
    """Bounded JSON read (raises ``ValueError`` incl. :class:`FileTooLarge`, or ``OSError``)."""
    return parse_json_bytes(read_bytes_bounded(path, max_bytes))


def read_metadata_csv(src: Path | bytes | None, max_bytes: int = MAX_JSON_BYTES) -> dict[str, dict[str, str]]:
    """Optional sidecar ``metadata.csv`` with at least ``file_name``; may add ``batch``/``contributor`` columns.

    Keys are the normalised relative POSIX ``file_name`` values. Returns ``{}`` if absent.
    """
    out: dict[str, dict[str, str]] = {}
    if src is None:
        return out
    if isinstance(src, (bytes, bytearray)):
        data = bytes(src)
    else:
        if not Path(src).is_file():
            return out
        data = read_bytes_bounded(src, max_bytes)
    text = data.decode("utf-8-sig", errors="replace")
    try:
        for row in csv.DictReader(io.StringIO(text, newline="")):
            fn = (row.get("file_name") or row.get("filename") or row.get("image") or "").strip()
            key = normalize_rel_path(fn)
            if key:
                out[key] = {str(k).strip(): (v or "").strip() for k, v in row.items()
                            if k and isinstance(v, (str, type(None)))}
    except csv.Error as e:  # NUL bytes, oversized fields, ... -> reported by the caller as a malformed CSV
        raise ValueError(f"malformed CSV: {e}") from e
    return out


# --------------------------------------------------------------------------------------------- YOLO names


def _strip_yaml_comment(line: str) -> str:
    """Remove a YAML comment (``#`` at line start or after whitespace, outside quotes)."""
    quote: str | None = None
    for i, ch in enumerate(line):
        if quote:
            if ch == quote:
                quote = None
        elif ch in ("'", '"'):
            quote = ch
        elif ch == "#" and (i == 0 or line[i - 1] in " \t"):
            return line[:i].rstrip()
    return line.rstrip()


def _unquote(s: str) -> str:
    s = s.strip()
    if len(s) >= 2 and s[0] == s[-1] == "'":
        return s[1:-1].replace("''", "'")
    if len(s) >= 2 and s[0] == s[-1] == '"':
        return s[1:-1].replace('\\"', '"').replace("\\\\", "\\")
    return s


def _split_flow(inner: str) -> list[str]:
    """Split a YAML flow collection body on top-level commas, respecting quotes."""
    items, buf, quote = [], [], None
    for ch in inner:
        if quote:
            buf.append(ch)
            if ch == quote:
                quote = None
        elif ch in ("'", '"'):
            quote = ch
            buf.append(ch)
        elif ch == ",":
            items.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    items.append("".join(buf))
    return [x.strip() for x in items if x.strip()]


def _split_key(item: str) -> tuple[str, str] | None:
    """Split ``key: value`` at the first colon outside quotes."""
    quote = None
    for i, ch in enumerate(item):
        if quote:
            if ch == quote:
                quote = None
        elif ch in ("'", '"'):
            quote = ch
        elif ch == ":":
            return item[:i].strip(), item[i + 1:].strip()
    return None


def _int_key(k: str) -> int | None:
    k = _unquote(k)
    return int(k) if re.fullmatch(r"\d{1,5}", k) else None  # class indices < 100000


def parse_yolo_names_map(text: str) -> tuple[dict[int, str] | None, int | None]:
    """Parse the ``names`` (and ``nc``) keys of an Ultralytics/YOLOv5 ``data.yaml`` without a YAML dependency.

    Supported forms: flow list ``names: [a, 'b c']`` (may span lines), flow map ``names: {0: a, 1: b}``,
    block map (``names:`` then indented ``0: a``) and block list (``names:`` then ``- a``, indented or at the
    key's column, as YAML allows). Returns ``({index: name}, nc)``; indices are preserved exactly (gaps stay
    gaps, so class indices are never shifted). ``None`` if no usable ``names`` key exists.
    """
    lines = [_strip_yaml_comment(ln) for ln in text.splitlines()]
    nc: int | None = None
    for ln in lines:
        m = re.match(r"^nc\s*:\s*(\d{1,6})\s*$", ln)
        if m:
            nc = int(m.group(1))
    start = None
    for pass_top_level in (True, False):
        for i, ln in enumerate(lines):
            pat = r"^names\s*:(.*)$" if pass_top_level else r"^\s+names\s*:(.*)$"
            if re.match(pat, ln):
                start = i
                break
        if start is not None:
            break
    if start is None:
        return None, nc
    head = lines[start]
    key_indent = len(head) - len(head.lstrip())
    rest = head.split(":", 1)[1].strip()
    if rest.startswith(("[", "{")):
        close = "]" if rest[0] == "[" else "}"
        body = rest
        j = start + 1
        while close not in body and j < len(lines) and j < start + 10_000:
            body += " " + lines[j].strip()
            j += 1
        if close not in body:
            return None, nc
        inner = body[1:body.rindex(close)]
        items = _split_flow(inner)
        if rest[0] == "[":
            return {i: _unquote(x) for i, x in enumerate(items)}, nc
        out: dict[int, str] = {}
        for it in items:
            kv = _split_key(it)
            if kv is None:
                return None, nc
            k = _int_key(kv[0])
            if k is None:
                return None, nc
            out[k] = _unquote(kv[1])
        return (out or None), nc
    if rest:
        return None, nc  # scalar value: not a names list
    indexed: dict[int, str] = {}
    listed: list[str] = []
    for ln in lines[start + 1:]:
        if not ln.strip():
            continue
        indent = len(ln) - len(ln.lstrip())
        body = ln.strip()
        if indent <= key_indent and not body.startswith("- ") and body != "-":
            break  # next key at the same or outer level
        if body.startswith("-"):
            listed.append(_unquote(body[1:]))
            continue
        kv = _split_key(body)
        if kv is None:
            break
        k = _int_key(kv[0])
        if k is None:
            break
        indexed[k] = _unquote(kv[1])
    if indexed:
        return indexed, nc
    if listed:
        return {i: n for i, n in enumerate(listed)}, nc
    return None, nc


def parse_yolo_names(text: str) -> list[str] | None:
    """List form of :func:`parse_yolo_names_map` (only when indices are contiguous from 0)."""
    names, _nc = parse_yolo_names_map(text)
    if not names:
        return None
    if sorted(names) != list(range(len(names))):
        return None
    return [names[i] for i in range(len(names))]


def parse_names_lines(text: str) -> dict[int, str] | None:
    """``classes.txt`` / ``obj.names``: one class per line, line number = class index (trailing blanks ignored)."""
    lines = [ln.strip() for ln in text.splitlines()]
    while lines and not lines[-1]:
        lines.pop()
    if not lines:
        return None
    return {i: n for i, n in enumerate(lines)}


# --------------------------------------------------------------------------------------------- misc


def finite_number(v: object) -> bool:
    """True for a JSON int/float that converts to a finite float (huge integers overflow: not finite)."""
    if not isinstance(v, (int, float)) or isinstance(v, bool):
        return False
    try:
        return math.isfinite(float(v))
    except OverflowError:
        return False


MAX_SAFE_ID_INT = 2**53 - 1  # larger integers cannot be carried through canonical (JCS / I-JSON) digests


def id_key(v: object) -> int | str | None:
    """Hashable, type-stable COCO id (ints and strings; integral floats -> int). None if unusable.

    Integers beyond +/-(2**53 - 1) are returned as their decimal string, so downstream canonical-JSON digests
    (which reject non-interoperable integers) never receive them.
    """
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, float):
        if not (math.isfinite(v) and v.is_integer()):
            return None
        v = int(v)
    if isinstance(v, int):
        return v if abs(v) <= MAX_SAFE_ID_INT else str(v)
    if isinstance(v, str) and v.strip():
        return v
    return None


def posix_parts(rel: str) -> list[str]:
    return list(PurePosixPath(rel).parts)


MAX_ISSUES_PER_CODE = 500  # per (code, contributor); the rest are counted in one summary issue


class IssueLog(list):
    """``list`` of :class:`ValidationIssue` that keeps at most ``cap`` entries per (code, contributor).

    A hostile annotation file can contain millions of malformed entries; recording one object per entry
    would exhaust memory on a small host. Excess issues are *counted*, and :meth:`finalize` appends one summary
    issue per affected (code, contributor) carrying ``details = {"suppressed": k, "total": n}``, so totals are
    never hidden.
    """

    def __init__(self, cap: int = MAX_ISSUES_PER_CODE):
        super().__init__()
        self.cap = cap
        self._counts: dict[tuple[str, str | None], int] = {}
        self._severity: dict[tuple[str, str | None], str] = {}
        self._submission: dict[tuple[str, str | None], str | None] = {}

    def append(self, item: ValidationIssue) -> None:  # type: ignore[override]
        key = (item.code, item.contributor)
        n = self._counts.get(key, 0) + 1
        self._counts[key] = n
        if n <= self.cap:
            self._severity.setdefault(key, item.severity)
            self._submission.setdefault(key, item.submission)
            super().append(item)

    def finalize(self) -> list[ValidationIssue]:
        out = list(self)
        for (code, contrib), n in sorted(self._counts.items(), key=lambda kv: (kv[0][0], kv[0][1] or "")):
            if n > self.cap:
                out.append(ValidationIssue(
                    code=code, severity=self._severity[(code, contrib)],
                    message=f"{n - self.cap} further '{code}' issue(s){' for ' + contrib if contrib else ''} are "
                            f"not listed individually ({n} in total)",
                    contributor=contrib, submission=self._submission[(code, contrib)],
                    details={"suppressed": n - self.cap, "total": n}))
        return out


def issue(issues: list[ValidationIssue], code: str, severity: str, message: str, **kw) -> None:
    issues.append(ValidationIssue(code=code, severity=severity, message=message, **kw))
