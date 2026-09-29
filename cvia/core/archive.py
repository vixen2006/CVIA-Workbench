"""Safe ZIP extraction for uploaded datasets and image batches.

Threats handled (each maps to a machine-readable :class:`ArchiveError` code or a *skipped* member):

* **Path traversal / zip slip** — member names are normalised (``\\`` -> ``/``) and rejected when absolute
  (``/etc/x``), drive-qualified (``C:\\x``, ``C:x``), UNC, or containing a ``..`` component anywhere
  (``path_traversal``). One unsafe name rejects the *whole* archive: an archive that tries to escape is not
  partially trusted. Directories are created one component at a time and a pre-existing symbolic link,
  junction or file anywhere on the way is refused, so nothing is ever created outside the extraction root.
* **Ambiguous archives** — two members that map to the same path (exact or case-insensitively, which collide
  on Windows/macOS file systems) are rejected (``duplicate_member``), so the bytes that are audited are
  unambiguous. Directory names that differ only by case (``Images/`` vs ``images/``) are merged under the
  first spelling seen, so the extracted tree - and therefore image ids and manifest digests - is identical on
  case-sensitive and case-insensitive file systems. Files are created with exclusive-create semantics, so
  extraction never overwrites or follows a pre-existing file or link in the destination (``extract_conflict``).
* **Links and special files** — members whose Unix mode marks them as a symlink, device, FIFO or socket are
  skipped; nothing but regular files and directories is ever created.
* **Resource exhaustion** — archive size is checked first (``upload_too_large``). The member count is taken
  from a byte-level walk of the central directory *before* :mod:`zipfile` parses it (``too_many_members``):
  ``zipfile`` materialises one ``ZipInfo`` object per entry, and a 23 MB archive holding 450 000 directory
  entries costs ~220 MB of RAM and ~8 s to open, which would take down a 512 MB host before any count check.
  The declared uncompressed total is checked next (``archive_too_large``); the aggregate compression ratio and
  each member's ratio are checked once the payload exceeds :data:`RATIO_CHECK_MIN_BYTES` (a tiny
  highly-compressible file is not a bomb) (``zip_bomb``). Decompressed bytes are *counted while streaming*, so
  a header that lies about sizes cannot exceed the limits either; CRC/stream errors surface as
  ``corrupt_member``. Members nested deeper than :data:`MAX_MEMBER_DEPTH` directories or with names longer
  than :data:`MAX_MEMBER_NAME_CHARS` are skipped (bounds the number of directories an archive can create).
* **Encrypted members** are refused (``encrypted_member``); unsupported compression methods are refused
  (``unsupported_compression``).
* **Disallowed content** — only data/annotation/image extensions are written (``DEFAULT_ALLOWED_EXT``);
  executables, scripts, pickles/checkpoints (``.py``, ``.exe``, ``.pt``, ``.pkl`` …) and nested archives
  (``.zip`` …) are skipped and listed in :attr:`ExtractionReport.skipped`. Hidden entries (any path component
  starting with ``.``) and ``__MACOSX`` resource forks are skipped.
* **Platform-hostile names** — on Windows, names with ``:`` (NTFS alternate data streams), reserved device
  names (``CON``, ``NUL``, ``COM1``, ``CONIN$`` …), characters invalid on NTFS, or a trailing dot/space are
  skipped because they cannot be written faithfully.

Everything is validated *before* the first byte is written (except stream-time size/CRC violations). On any
error, files written by the failing call are removed; the caller owns ``dest`` and should use a fresh,
empty directory per upload.

Limits of the method: the central-directory walk mirrors :mod:`zipfile`'s own discovery rules (end record at
the end of the file or within the trailing 64 KiB comment window; ZIP64 record immediately before its locator)
so both see the same directory; an archive that :mod:`zipfile` cannot parse is reported as ``bad_zip``.
"""

from __future__ import annotations

import hashlib
import io
import os
import stat
import struct
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import BinaryIO

from cvia.config import Limits

DEFAULT_ALLOWED_EXT = {
    ".json", ".txt", ".yaml", ".yml", ".csv", ".names",
    ".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff",
}

#: Compression-ratio checks apply only once this many (declared) bytes would be produced.
RATIO_CHECK_MIN_BYTES = 1024 * 1024
#: A single member may be this many times more compressible than the aggregate limit (text compresses well).
MEMBER_RATIO_FACTOR = 4.0
#: Members nested deeper than this many path components are skipped.
MAX_MEMBER_DEPTH = 32
#: Members whose (stored) name is longer than this are skipped.
MAX_MEMBER_NAME_CHARS = 1024

_CHUNK = 64 * 1024
_WINDOWS_RESERVED = {
    "con", "prn", "aux", "nul", "conin$", "conout$",
    *(f"com{i}" for i in (*range(1, 10), "¹", "²", "³")), *(f"lpt{i}" for i in (*range(1, 10), "¹", "²", "³")),
}
_WINDOWS_INVALID_CHARS = set('<>:"|?*')

# ZIP structures (APPNOTE.TXT 4.3.12 / 4.3.14-16); layouts identical to the ones zipfile uses.
_EOCD = struct.Struct("<4s4H2LH")  # end of central directory record (22 bytes)
_EOCD64_LOCATOR = struct.Struct("<4sLQL")  # 20 bytes
_EOCD64 = struct.Struct("<4sQ2H2L4Q")  # 56 bytes
_CD_HEADER_SIZE = 46
_MAX_COMMENT = 0xFFFF


class ArchiveError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass
class ExtractionReport:
    root: Path
    extracted: list[str] = field(default_factory=list)  # POSIX paths relative to root (as written)
    skipped: list[tuple[str, str]] = field(default_factory=list)  # (member name, reason)
    total_bytes: int = 0
    n_members: int = 0
    archive_sha256: str = ""


def _safe_member_path(name: str) -> PurePosixPath | None:
    """Normalised relative POSIX path for a member name, or None if the name is unsafe."""
    if not name or "\x00" in name:
        return None
    norm = name.replace("\\", "/")
    if norm.startswith("/") or (len(norm) > 1 and norm[1] == ":"):
        return None
    parts = [x for x in norm.split("/") if x not in ("", ".")]
    if not parts or any(x == ".." for x in parts):
        return None
    return PurePosixPath(*parts)


def _windows_unsafe(rel: PurePosixPath) -> str | None:
    for part in rel.parts:
        if any(ch in _WINDOWS_INVALID_CHARS or ord(ch) < 32 for ch in part):
            return "name contains characters that are invalid on Windows (e.g. ':' alternate data stream)"
        if part.endswith((".", " ")):
            return "name ends with a dot or space (not representable on Windows)"
        if part.split(".", 1)[0].strip().lower() in _WINDOWS_RESERVED:
            return "reserved Windows device name"
    return None


def _member_kind(info: zipfile.ZipInfo) -> str:
    mode = (info.external_attr >> 16) & 0xFFFF
    if not mode:
        return "file"
    if stat.S_ISLNK(mode):
        return "symlink"
    fmt = stat.S_IFMT(mode)
    if fmt == 0 or stat.S_ISREG(mode):
        return "file"
    if stat.S_ISDIR(mode):
        return "dir"
    return "special"


def _central_directory_count(fp: BinaryIO, limit: int) -> int | None:
    """Number of central-directory entries :mod:`zipfile` would parse, counting at most ``limit + 1``.

    Walks the fixed-size directory headers without creating objects. Returns ``None`` when no end-of-central-
    directory record is found (``zipfile`` then rejects the archive itself).
    """
    fp.seek(0, 2)
    size = fp.tell()
    if size < _EOCD.size:
        return None
    fp.seek(size - _EOCD.size)
    tail = fp.read(_EOCD.size)
    if tail[:4] == b"PK\x05\x06" and tail[-2:] == b"\x00\x00":
        eocd_pos, rec = size - _EOCD.size, tail
    else:  # archive comment present: the record lies within the trailing 64 KiB
        start = max(size - _MAX_COMMENT - _EOCD.size, 0)
        fp.seek(start)
        window = fp.read(_MAX_COMMENT + _EOCD.size)
        i = window.rfind(b"PK\x05\x06")
        if i < 0 or len(window) - i < _EOCD.size:
            return None
        eocd_pos, rec = start + i, window[i:i + _EOCD.size]
    size_cd = int(_EOCD.unpack(rec)[5])  # the entry-count fields are ignored, exactly as zipfile does
    zip64_extra = 0
    if eocd_pos >= _EOCD64_LOCATOR.size + _EOCD64.size:
        fp.seek(eocd_pos - _EOCD64_LOCATOR.size)
        loc = fp.read(_EOCD64_LOCATOR.size)
        if len(loc) == _EOCD64_LOCATOR.size and loc[:4] == b"PK\x06\x07":
            fp.seek(eocd_pos - _EOCD64_LOCATOR.size - _EOCD64.size)
            r64 = fp.read(_EOCD64.size)
            if len(r64) == _EOCD64.size and r64[:4] == b"PK\x06\x06":
                size_cd = int(_EOCD64.unpack(r64)[8])
                zip64_extra = _EOCD64_LOCATOR.size + _EOCD64.size
    start_dir = eocd_pos - size_cd - zip64_extra
    if start_dir < 0:
        return None
    count = 0
    pos = 0
    while pos < size_cd:
        fp.seek(start_dir + pos)
        hdr = fp.read(_CD_HEADER_SIZE)
        if len(hdr) != _CD_HEADER_SIZE or hdr[:4] != b"PK\x01\x02":
            break  # zipfile raises BadZipFile on the same bytes
        n_name, n_extra, n_comment = struct.unpack_from("<3H", hdr, 28)
        pos += _CD_HEADER_SIZE + n_name + n_extra + n_comment
        count += 1
        if count > limit:
            break
    return count


def _is_link(p: Path) -> bool:
    isjunction = getattr(os.path, "isjunction", None)  # Python >= 3.12
    return os.path.islink(p) or (isjunction is not None and bool(isjunction(p)))


def _ensure_dir(dest: Path, parts: tuple[str, ...], made: set[tuple[str, ...]]) -> Path:
    """Create ``dest/parts...`` one component at a time, refusing links and files on the way."""
    cur = dest
    for i, part in enumerate(parts):
        cur = cur / part
        key = parts[: i + 1]
        if key in made:
            continue
        if _is_link(cur):
            raise ArchiveError("path_traversal",
                               f"{'/'.join(key)} is a pre-existing link in the extraction directory; not followed")
        try:
            os.mkdir(cur)
        except FileExistsError:
            if not cur.is_dir():
                raise ArchiveError("extract_conflict",
                                   f"{'/'.join(key)} already exists in the extraction directory and is not a "
                                   "directory") from None
        made.add(key)
    return cur


def safe_extract_zip(
    src: bytes | str | Path,
    dest: str | Path,
    limits: Limits,
    allowed_ext: set[str] | None = None,
) -> ExtractionReport:
    """Validate and extract ``src`` (ZIP bytes or path) into ``dest`` under ``limits``.

    Returns an :class:`ExtractionReport`; raises :class:`ArchiveError` (see module docstring for codes).
    """
    allowed = {e.lower() for e in (allowed_ext or DEFAULT_ALLOWED_EXT)}
    dest = Path(dest).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    report = ExtractionReport(root=dest)

    fobj: BinaryIO
    if isinstance(src, (bytes, bytearray, memoryview)):
        data = bytes(src)
        if len(data) > limits.max_upload_bytes:
            raise ArchiveError("upload_too_large", f"archive is {len(data)} bytes (limit {limits.max_upload_bytes})")
        report.archive_sha256 = hashlib.sha256(data).hexdigest()
        fobj = io.BytesIO(data)
        archive_size = len(data)
    else:
        try:
            fobj = open(src, "rb")  # noqa: SIM115 - closed in the finally block below
        except OSError as e:
            raise ArchiveError("bad_zip", f"cannot read archive file: {e}") from e
    try:
        if not isinstance(src, (bytes, bytearray, memoryview)):
            archive_size = os.fstat(fobj.fileno()).st_size
            if archive_size > limits.max_upload_bytes:
                raise ArchiveError("upload_too_large",
                                   f"archive is {archive_size} bytes (limit {limits.max_upload_bytes})")
            h = hashlib.sha256()
            for chunk in iter(lambda: fobj.read(1024 * 1024), b""):
                h.update(chunk)
            report.archive_sha256 = h.hexdigest()
        _extract_all(fobj, archive_size, dest, limits, allowed, report)
    finally:
        fobj.close()
    return report


def _extract_all(fobj: BinaryIO, archive_size: int, dest: Path, limits: Limits, allowed: set[str],
                 report: ExtractionReport) -> None:
    try:
        n_cd = _central_directory_count(fobj, limits.max_archive_members)
    except (OSError, struct.error) as e:
        raise ArchiveError("bad_zip", f"not a valid ZIP archive: {e}") from e
    if n_cd is not None and n_cd > limits.max_archive_members:
        raise ArchiveError("too_many_members",
                           f"archive has more than {limits.max_archive_members} members "
                           f"(limit {limits.max_archive_members})")
    fobj.seek(0)
    try:
        zf = zipfile.ZipFile(fobj)
    except (zipfile.BadZipFile, zipfile.LargeZipFile, OSError, EOFError, ValueError, struct.error) as e:
        raise ArchiveError("bad_zip", f"not a valid ZIP archive: {e}") from e

    with zf:
        infos = zf.infolist()
        report.n_members = len(infos)
        if len(infos) > limits.max_archive_members:
            raise ArchiveError("too_many_members",
                               f"archive has {len(infos)} members (limit {limits.max_archive_members})")
        declared_total = sum(max(0, i.file_size) for i in infos)
        if declared_total > limits.max_uncompressed_bytes:
            raise ArchiveError("archive_too_large",
                               f"declared uncompressed size {declared_total} bytes exceeds the limit of "
                               f"{limits.max_uncompressed_bytes} bytes")
        ratio = declared_total / max(archive_size, 1)
        if declared_total > RATIO_CHECK_MIN_BYTES and ratio > limits.max_compression_ratio:
            raise ArchiveError("zip_bomb",
                               f"aggregate compression ratio {ratio:.0f}:1 exceeds the limit of "
                               f"{limits.max_compression_ratio:.0f}:1")

        plan = _plan(infos, allowed, limits, report)
        _write(zf, plan, dest, limits, report)


def _plan(infos: list[zipfile.ZipInfo], allowed: set[str], limits: Limits,
          report: ExtractionReport) -> list[tuple[zipfile.ZipInfo, PurePosixPath]]:
    """Pass 1: validate every member name and decide what to extract (nothing is written)."""
    plan: list[tuple[zipfile.ZipInfo, PurePosixPath]] = []
    seen: dict[str, str] = {}
    dir_spelling: dict[str, str] = {}
    member_limit = limits.max_compression_ratio * MEMBER_RATIO_FACTOR
    for info in infos:
        rel = _safe_member_path(info.filename)
        if rel is None:
            if info.filename.replace("\\", "/").strip("/") in ("", "."):
                continue  # a bare "./" directory entry writes nothing
            raise ArchiveError("path_traversal", f"unsafe member path rejected: {info.filename!r}")
        if info.is_dir():
            continue
        kind = _member_kind(info)
        if kind == "dir":
            continue
        if kind in ("symlink", "special"):
            report.skipped.append((info.filename, "symbolic link or special file"))
            continue
        if any(p.startswith(".") for p in rel.parts) or "__MACOSX" in rel.parts:
            report.skipped.append((info.filename, "hidden/system file"))
            continue
        ext = rel.suffix.lower()
        if ext not in allowed:
            report.skipped.append((info.filename, f"file type {ext or '(none)'} not accepted"))
            continue
        if len(rel.parts) > MAX_MEMBER_DEPTH or len(info.filename) > MAX_MEMBER_NAME_CHARS:
            why = f"path deeper than {MAX_MEMBER_DEPTH} levels or longer than {MAX_MEMBER_NAME_CHARS} characters"
            report.skipped.append((info.filename, why))
            continue
        if os.name == "nt":
            why = _windows_unsafe(rel)
            if why is not None:
                report.skipped.append((info.filename, why))
                continue
        if info.flag_bits & 0x1:
            raise ArchiveError("encrypted_member", f"encrypted archive members are not supported: {info.filename}")
        # directories that differ only by case are merged under the first spelling (platform-independent tree)
        canon: list[str] = []
        for part in rel.parts[:-1]:
            canon.append(dir_spelling.setdefault("/".join(canon + [part]).casefold(), part))
        rel = PurePosixPath(*canon, rel.parts[-1])
        key = rel.as_posix().casefold()
        if key in seen:
            raise ArchiveError("duplicate_member",
                               f"members {seen[key]!r} and {info.filename!r} map to the same file "
                               "(ambiguous archive)")
        seen[key] = info.filename
        if info.file_size > RATIO_CHECK_MIN_BYTES and info.file_size / max(info.compress_size, 1) > member_limit:
            raise ArchiveError("zip_bomb", f"member compression ratio too high: {info.filename}")
        plan.append((info, rel))

    # every parent directory of a planned file must not collide with a planned file
    files = {rel.as_posix().casefold() for _, rel in plan}
    for _, rel in plan:
        for parent in list(rel.parents)[:-1]:
            if parent.as_posix().casefold() in files:
                raise ArchiveError("duplicate_member",
                                   f"{rel.as_posix()!r} is nested under a member that is a file ({parent.as_posix()!r})")
    return plan


def _write(zf: zipfile.ZipFile, plan: list[tuple[zipfile.ZipInfo, PurePosixPath]], dest: Path, limits: Limits,
           report: ExtractionReport) -> None:
    """Pass 2: extract the planned members, counting real decompressed bytes."""
    total = 0
    written_paths: list[Path] = []
    made_dirs: set[tuple[str, ...]] = set()
    try:
        for info, rel in plan:
            parent = _ensure_dir(dest, rel.parts[:-1], made_dirs)
            target = parent / rel.parts[-1]
            written = 0
            try:
                with open(target, "xb") as out:  # exclusive create: never overwrite / follow an existing entry
                    written_paths.append(target)
                    with zf.open(info) as src_f:
                        while True:
                            chunk = src_f.read(_CHUNK)
                            if not chunk:
                                break
                            written += len(chunk)
                            total += len(chunk)
                            if written > info.file_size or total > limits.max_uncompressed_bytes:
                                raise ArchiveError("zip_bomb",
                                                   "decompressed data exceeds the declared or allowed size")
                            out.write(chunk)
            except FileExistsError as e:
                raise ArchiveError("extract_conflict",
                                   f"{rel.as_posix()} already exists in the extraction directory") from e
            report.extracted.append(rel.as_posix())
    except ArchiveError:
        _remove(written_paths)
        raise
    except NotImplementedError as e:
        _remove(written_paths)
        raise ArchiveError("unsupported_compression", f"unsupported compression method: {e}") from e
    except (zipfile.BadZipFile, zlib.error, EOFError, RuntimeError, struct.error) as e:
        _remove(written_paths)
        raise ArchiveError("corrupt_member", f"corrupt archive member: {e}") from e
    except OSError as e:
        _remove(written_paths)
        raise ArchiveError("extract_failed", f"cannot write extracted file: {e}") from e
    report.total_bytes = total


def _remove(paths: list[Path]) -> None:
    for p in paths:
        try:
            p.unlink()
        except OSError:
            pass
