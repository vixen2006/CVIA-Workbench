"""I/O safety: hostile ZIP archives (cvia.core.archive) and hostile / unusual images (cvia.core.imageio).

Archives are crafted in-test, including byte-level patches for things ``zipfile`` refuses to write (backslash
names, lying size fields, encryption flags). Small :class:`Limits` instances keep every test fast.
"""

from __future__ import annotations

import dataclasses
import hashlib
import io
import os
import stat
import struct
import warnings
import zipfile
import zlib
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from cvia.config import LOCAL_LIMITS, PUBLIC_LIMITS
from cvia.core import archive as archive_mod
from cvia.core.archive import (
    MAX_MEMBER_DEPTH,
    MAX_MEMBER_NAME_CHARS,
    RATIO_CHECK_MIN_BYTES,
    ArchiveError,
    safe_extract_zip,
)
from cvia.core.imageio import (
    ALLOWED_FORMATS,
    ImageLoadError,
    load_rgb,
    probe_image,
    probe_size,
)

LIM = dataclasses.replace(
    PUBLIC_LIMITS, max_upload_bytes=8 * 1024 * 1024, max_archive_members=50,
    max_uncompressed_bytes=16 * 1024 * 1024, max_compression_ratio=20.0,
)


# ============================================================================================ helpers


def make_zip(members: list[tuple[str | zipfile.ZipInfo, bytes]], compression: int = zipfile.ZIP_DEFLATED) -> bytes:
    buf = io.BytesIO()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # zipfile warns on duplicate names (tested on purpose)
        with zipfile.ZipFile(buf, "w", compression) as z:
            for name, data in members:
                z.writestr(name, data)
    return buf.getvalue()


def patch_name(data: bytes, placeholder: str, real: str) -> bytes:
    """Replace a member name in both the local header and the central directory (same length)."""
    a, b = placeholder.encode(), real.encode()
    assert len(a) == len(b) and data.count(a) == 2
    return data.replace(a, b)


def _headers(data: bytes, sig: bytes) -> list[int]:
    out, i = [], data.find(sig)
    while i >= 0:
        out.append(i)
        i = data.find(sig, i + 1)
    return out


def patch_sizes(data: bytes, uncompressed: int) -> bytes:
    """Make every header *declare* ``uncompressed`` bytes (the real stream is unchanged)."""
    buf = bytearray(data)
    for off in _headers(data, b"PK\x03\x04"):
        struct.pack_into("<I", buf, off + 22, uncompressed)
    for off in _headers(data, b"PK\x01\x02"):
        struct.pack_into("<I", buf, off + 24, uncompressed)
    return bytes(buf)


def patch_encrypted_flag(data: bytes) -> bytes:
    buf = bytearray(data)
    for off in _headers(data, b"PK\x03\x04"):
        struct.pack_into("<H", buf, off + 6, struct.unpack_from("<H", buf, off + 6)[0] | 0x1)
    for off in _headers(data, b"PK\x01\x02"):
        struct.pack_into("<H", buf, off + 8, struct.unpack_from("<H", buf, off + 8)[0] | 0x1)
    return bytes(buf)


def listing(root: Path) -> list[str]:
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())


def jpeg(w: int = 64, h: int = 48, seed: int = 0) -> bytes:
    arr = np.random.default_rng(seed).integers(0, 255, (h, w, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def encode(im: Image.Image, fmt: str, **kw) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format=fmt, **kw)
    return buf.getvalue()


def png_header_only(w: int, h: int) -> bytes:
    def chunk(t: bytes, d: bytes) -> bytes:
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(b"\x00" * 64)) + chunk(b"IEND", b"")


# ============================================================================================ archives: traversal


@pytest.mark.parametrize("name", ["../evil.txt", "/etc/evil.txt", "a/../../evil.txt", "C:/evil.txt", "C:evil.txt",
                                  "//server/share/evil.txt"])
def test_zip_slip_names_rejected_before_anything_is_written(tmp_path, name):
    data = make_zip([("ok.json", b"{}"), (name, b"pwned")])
    dest = tmp_path / "x" / "dest"
    with pytest.raises(ArchiveError) as e:
        safe_extract_zip(data, dest, LIM)
    assert e.value.code == "path_traversal"
    assert listing(dest) == []  # validated before the first write: not even ok.json
    assert not any(p.name == "evil.txt" for p in tmp_path.rglob("*"))


@pytest.mark.parametrize("real", ["..\\evil.txt", "C:\\evil.txt", "a\\..\\..\\evl.txt"])
def test_zip_slip_backslash_names_rejected(tmp_path, real):
    placeholder = real.replace("\\", "_")
    data = patch_name(make_zip([(placeholder, b"pwned")]), placeholder, real)
    with pytest.raises(ArchiveError) as e:
        safe_extract_zip(data, tmp_path / "dest", LIM)
    assert e.value.code == "path_traversal"
    assert not any(p.suffix == ".txt" for p in tmp_path.rglob("*"))


def test_dot_directory_entries_are_harmless(tmp_path):
    # a bare "./" directory entry writes nothing and is not an attack; "." components are dropped
    data = make_zip([("./", b""), ("sub/./a.json", b"{}")])
    rep = safe_extract_zip(data, tmp_path / "d", LIM)
    assert rep.extracted == ["sub/a.json"]


# ============================================================================================ archives: links


@pytest.mark.parametrize("kind", [stat.S_IFLNK, stat.S_IFIFO, stat.S_IFCHR, stat.S_IFSOCK])
def test_symlink_and_special_members_are_skipped(tmp_path, kind):
    zi = zipfile.ZipInfo("images/link.jpg")
    zi.create_system = 3
    zi.external_attr = (kind | 0o777) << 16
    regular = zipfile.ZipInfo("images/real.jpg")
    regular.create_system = 3
    regular.external_attr = (stat.S_IFREG | 0o644) << 16
    data = make_zip([(zi, b"/etc/passwd"), (regular, jpeg())])
    rep = safe_extract_zip(data, tmp_path / "d", LIM)
    assert rep.extracted == ["images/real.jpg"]
    assert rep.skipped == [("images/link.jpg", "symbolic link or special file")]
    link = tmp_path / "d" / "images" / "link.jpg"
    assert not link.exists() and not link.is_symlink()


# ============================================================================================ archives: bombs


def test_zip_bomb_aggregate_ratio(tmp_path):
    data = make_zip([("big.json", b"0" * (4 * 1024 * 1024))])
    assert len(data) < 16 * 1024
    with pytest.raises(ArchiveError) as e:
        safe_extract_zip(data, tmp_path / "d", LIM)
    assert e.value.code == "zip_bomb"
    assert listing(tmp_path / "d") == []


def test_zip_bomb_single_member_ratio_hidden_by_incompressible_padding(tmp_path):
    noise = np.random.default_rng(0).integers(0, 256, 2 * 1024 * 1024, dtype=np.uint8).tobytes()
    data = make_zip([("noise.jpg", noise), ("bomb.json", b"\x00" * (2 * 1024 * 1024))])
    with pytest.raises(ArchiveError) as e:
        safe_extract_zip(data, tmp_path / "d", LIM)
    assert e.value.code == "zip_bomb" and "bomb.json" in str(e.value)


def test_small_compressible_files_are_not_bombs(tmp_path):
    data = make_zip([("annotations.json", b'{"images": []}' + b" " * (RATIO_CHECK_MIN_BYTES // 2))])
    rep = safe_extract_zip(data, tmp_path / "d", LIM)
    assert rep.extracted == ["annotations.json"]


def test_uncompressed_size_limit(tmp_path):
    lim = dataclasses.replace(LIM, max_uncompressed_bytes=1024 * 1024, max_compression_ratio=1e9)
    data = make_zip([("a.json", b"1" * (2 * 1024 * 1024))])
    with pytest.raises(ArchiveError) as e:
        safe_extract_zip(data, tmp_path / "d", lim)
    assert e.value.code == "archive_too_large"


def test_lying_size_header_is_caught_while_streaming(tmp_path):
    """Headers claim 100 bytes; the stream holds 1 MiB. Output is capped and the CRC mismatch rejects it."""
    data = patch_sizes(make_zip([("a.json", b"\x00" * (1024 * 1024))]), 100)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        assert z.infolist()[0].file_size == 100
    with pytest.raises(ArchiveError) as e:
        safe_extract_zip(data, tmp_path / "d", LIM)
    assert e.value.code in {"corrupt_member", "zip_bomb"}
    assert listing(tmp_path / "d") == []  # the partial file was removed


def test_too_many_members(tmp_path):
    data = make_zip([(f"f{i}.json", b"{}") for i in range(LIM.max_archive_members + 1)])
    with pytest.raises(ArchiveError) as e:
        safe_extract_zip(data, tmp_path / "d", LIM)
    assert e.value.code == "too_many_members"


def test_upload_size_limit_bytes_and_path(tmp_path):
    lim = dataclasses.replace(LIM, max_upload_bytes=1000)
    data = make_zip([("a.jpg", jpeg(80, 80))], compression=zipfile.ZIP_STORED)
    with pytest.raises(ArchiveError) as e:
        safe_extract_zip(data, tmp_path / "d", lim)
    assert e.value.code == "upload_too_large"
    p = tmp_path / "up.zip"
    p.write_bytes(data)
    with pytest.raises(ArchiveError) as e:
        safe_extract_zip(p, tmp_path / "d2", lim)
    assert e.value.code == "upload_too_large"
    rep = safe_extract_zip(p, tmp_path / "d3", LIM)  # path input works and is hashed like bytes input
    assert rep.archive_sha256 == hashlib.sha256(data).hexdigest()


# ============================================================================================ archives: content


def test_encrypted_member_rejected(tmp_path):
    data = patch_encrypted_flag(make_zip([("a.json", b"{}")]))
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        assert z.infolist()[0].flag_bits & 0x1
    with pytest.raises(ArchiveError) as e:
        safe_extract_zip(data, tmp_path / "d", LIM)
    assert e.value.code == "encrypted_member"


def test_disallowed_types_hidden_files_and_nested_archives_are_skipped(tmp_path):
    inner = make_zip([("inner.json", b"{}"), ("inner.jpg", jpeg())])
    members = [
        ("images/a.jpg", jpeg()), ("annotations.json", b"{}"), ("data.yaml", b"names: [a]"),
        ("tools/run.py", b"import os"), ("bin/x.exe", b"MZ"), ("weights/model.pt", b"\x80\x02"),
        ("weights/model.pkl", b"\x80\x04"), ("weights/model.onnx", b"\x08\x07"), ("setup.sh", b"rm -rf /"),
        ("lib.dll", b"MZ"), ("nested.zip", inner), ("more.tar.gz", b"\x1f\x8b"), ("noext", b"x"),
        (".env", b"SECRET=1"), (".git/config", b"[core]"), ("images/._a.jpg", b"\x00\x05"),
        ("__MACOSX/images/._a.jpg", b"\x00\x05"), ("images/.hidden/b.jpg", jpeg(seed=2)),
    ]
    rep = safe_extract_zip(make_zip(members), tmp_path / "d", LIM)
    assert sorted(rep.extracted) == ["annotations.json", "data.yaml", "images/a.jpg"]
    assert listing(tmp_path / "d") == ["annotations.json", "data.yaml", "images/a.jpg"]
    reasons = dict(rep.skipped)
    for name in ("tools/run.py", "bin/x.exe", "weights/model.pt", "weights/model.pkl", "weights/model.onnx",
                 "setup.sh", "lib.dll", "nested.zip", "more.tar.gz", "noext"):
        assert "not accepted" in reasons[name], name
    for name in (".env", ".git/config", "images/._a.jpg", "__MACOSX/images/._a.jpg", "images/.hidden/b.jpg"):
        assert reasons[name] == "hidden/system file", name
    assert not any(p.name.startswith("inner") for p in (tmp_path / "d").rglob("*"))  # nested zip not expanded
    assert rep.total_bytes == sum((tmp_path / "d" / n).stat().st_size for n in rep.extracted)


def test_custom_allowed_extensions(tmp_path):
    rep = safe_extract_zip(make_zip([("a.JPG", jpeg()), ("b.json", b"{}")]), tmp_path / "d", LIM,
                           allowed_ext={".jpg"})
    assert rep.extracted == ["a.JPG"] and rep.skipped == [("b.json", "file type .json not accepted")]


@pytest.mark.parametrize("names", [["a.json", "a.json"], ["Images/A.jpg", "images/a.JPG"],
                                   ["x/a.json", "x/a.json/b.json"]])
def test_ambiguous_duplicate_members_rejected(tmp_path, names):
    data = make_zip([(n, b"{}" if n.endswith(".json") else jpeg()) for n in names])
    with pytest.raises(ArchiveError) as e:
        safe_extract_zip(data, tmp_path / "d", LIM)
    assert e.value.code == "duplicate_member"
    assert listing(tmp_path / "d") == []


def test_extraction_never_overwrites_existing_files(tmp_path):
    dest = tmp_path / "d"
    (dest / "images").mkdir(parents=True)
    (dest / "images" / "a.jpg").write_bytes(b"original")
    with pytest.raises(ArchiveError) as e:
        safe_extract_zip(make_zip([("images/a.jpg", jpeg())]), dest, LIM)
    assert e.value.code == "extract_conflict"
    assert (dest / "images" / "a.jpg").read_bytes() == b"original"


def test_not_a_zip_and_corrupt_member(tmp_path):
    with pytest.raises(ArchiveError) as e:
        safe_extract_zip(b"PK\x03\x04 definitely not a zip", tmp_path / "d", LIM)
    assert e.value.code == "bad_zip"
    payload = np.random.default_rng(3).integers(0, 256, 4000, dtype=np.uint8).tobytes().hex().encode()
    data = bytearray(make_zip([("a.json", payload)]))  # ~4 KB deflate stream
    start = data.find(b"PK\x03\x04") + 30 + len("a.json")
    data[start + 5:start + 25] = b"\xff" * 20  # damage the deflate stream
    with pytest.raises(ArchiveError) as e:
        safe_extract_zip(bytes(data), tmp_path / "d2", LIM)
    assert e.value.code == "corrupt_member"
    assert listing(tmp_path / "d2") == []


def test_extraction_report_and_nested_directories(tmp_path):
    data = make_zip([("root/contributions/A/images/x.jpg", jpeg()), ("root/contributions/A/annotations.json", b"{}")])
    rep = safe_extract_zip(data, tmp_path / "d", LIM)
    assert rep.n_members == 2 and rep.archive_sha256 == hashlib.sha256(data).hexdigest()
    assert sorted(rep.extracted) == ["root/contributions/A/annotations.json", "root/contributions/A/images/x.jpg"]
    assert rep.root == (tmp_path / "d").resolve()


@pytest.mark.skipif(os.name != "nt", reason="Windows-only file-name hazards")
def test_windows_hostile_names_are_skipped(tmp_path):
    data = make_zip([("img:stream.jpg", jpeg()), ("con.json", b"{}"), ("images/aux.jpg", jpeg()),
                     ("CONIN$.json", b"{}"), ("ok.json", b"{}")])
    rep = safe_extract_zip(data, tmp_path / "d", LIM)
    assert rep.extracted == ["ok.json"]
    assert {n for n, _r in rep.skipped} == {"img:stream.jpg", "con.json", "images/aux.jpg", "CONIN$.json"}


@pytest.mark.skipif(os.name == "nt", reason="POSIX allows ':' in file names")
def test_posix_colon_names_are_kept(tmp_path):
    rep = safe_extract_zip(make_zip([("2026-09-28T10:00:00.jpg", jpeg())]), tmp_path / "d", LIM)
    assert rep.extracted == ["2026-09-28T10:00:00.jpg"]


# ============================================================================================ images


def test_decompression_bomb_header_is_rejected_without_decoding():
    bomb = png_header_only(30000, 30000)
    assert len(bomb) < 200
    with pytest.raises(ImageLoadError) as e:
        probe_size(bomb)
    assert e.value.code == "decompression_bomb"
    with pytest.raises(ImageLoadError) as e:
        load_rgb(bomb)
    assert e.value.code == "decompression_bomb"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", Image.DecompressionBombWarning)
        with pytest.raises(ImageLoadError) as e:
            load_rgb(png_header_only(9000, 9000))  # below Pillow's hard error, above our limits
    assert e.value.code == "image_too_large"


def test_large_but_valid_image_rejected_by_limits_before_decode():
    big = encode(Image.new("RGB", (2000, 1500), (10, 20, 30)), "PNG")
    assert probe_size(big) == (2000, 1500, "PNG")
    with pytest.raises(ImageLoadError) as e:
        load_rgb(big, max_pixels=1_000_000, max_side=4096)
    assert e.value.code == "image_too_large"
    with pytest.raises(ImageLoadError) as e:
        load_rgb(big, max_pixels=10_000_000, max_side=1024)
    assert e.value.code == "image_too_large"
    assert load_rgb(big, max_pixels=4_000_000, max_side=4096).shape == (1500, 2000, 3)


def test_truncated_jpeg_and_png():
    full = jpeg(96, 64)
    half = full[: len(full) // 2]
    assert probe_size(half)[:2] == (96, 64)  # the header survives truncation ...
    with pytest.raises(ImageLoadError) as e:
        load_rgb(half)  # ... but decoding does not
    assert e.value.code == "corrupt_image"
    with pytest.raises(ImageLoadError) as e:
        probe_size(full[:12])
    assert e.value.code in {"corrupt_image", "unreadable_image"}
    arr = np.random.default_rng(1).integers(0, 255, (64, 64, 3), dtype=np.uint8)
    png = encode(Image.fromarray(arr), "PNG")
    with pytest.raises(ImageLoadError) as e:
        load_rgb(png[: len(png) // 2])
    assert e.value.code == "corrupt_image"


def test_unsupported_formats_are_rejected():
    gif = encode(Image.new("RGB", (8, 8), (255, 0, 0)), "GIF")
    ico = encode(Image.new("RGB", (16, 16), (0, 255, 0)), "ICO")
    eps = b"%!PS-Adobe-3.0 EPSF-3.0\n%%BoundingBox: 0 0 10 10\nshowpage\n"
    pdf = b"%PDF-1.4\n1 0 obj << >> endobj\n"
    for data in (gif, ico, eps, pdf):
        for fn in (probe_size, load_rgb):
            with pytest.raises(ImageLoadError) as e:
                fn(data)
            assert e.value.code == "unsupported_format", (data[:8], fn.__name__)
    for junk in (b"plain text renamed to .jpg", b"", b"\x00" * 100):
        with pytest.raises(ImageLoadError) as e:
            load_rgb(junk)
        assert e.value.code == "unreadable_image"


def test_non_allowed_parsers_never_see_the_bytes(monkeypatch):
    from PIL import EpsImagePlugin, GifImagePlugin

    def boom(self):
        raise AssertionError("parser outside the allow-list was invoked")

    monkeypatch.setattr(EpsImagePlugin.EpsImageFile, "_open", boom)
    monkeypatch.setattr(GifImagePlugin.GifImageFile, "_open", boom)
    for data in (b"%!PS-Adobe-3.0 EPSF-3.0\n", encode(Image.new("RGB", (4, 4)), "GIF")):
        with pytest.raises(ImageLoadError) as e:
            load_rgb(data)
        assert e.value.code == "unsupported_format"


def test_text_file_with_image_extension(tmp_path):
    p = tmp_path / "photo.jpg"
    p.write_text("definitely not a photo")
    with pytest.raises(ImageLoadError) as e:
        load_rgb(p)
    assert e.value.code == "unreadable_image"


def test_16bit_png_is_scaled_not_stretched():
    a = np.array([[0, 257 * 100, 65535, 1000]], dtype=np.uint16)
    out = load_rgb(encode(Image.fromarray(a), "PNG"))
    assert out.dtype == np.uint8 and out.shape == (1, 4, 3)
    assert out[0, :, 0].tolist() == [0, 100, 255, 3]
    assert (out[..., 0] == out[..., 1]).all() and (out[..., 1] == out[..., 2]).all()
    dark = np.full((8, 8), 1000, np.uint16)  # a dark 16-bit frame must stay dark (no per-image stretch)
    assert load_rgb(encode(Image.fromarray(dark), "PNG")).max() == 3


def test_alpha_and_palette_images_decode_to_rgb():
    rgba = Image.new("RGBA", (2, 1))
    rgba.putpixel((0, 0), (255, 0, 0, 128))
    rgba.putpixel((1, 0), (0, 255, 0, 0))
    out = load_rgb(encode(rgba, "PNG"))
    assert out.shape == (1, 2, 3) and out.dtype == np.uint8
    assert abs(int(out[0, 0, 0]) - 128) <= 1 and out[0, 0, 1:].tolist() == [0, 0]
    assert out[0, 1].tolist() == [0, 0, 0]  # fully transparent -> black background
    la = Image.new("LA", (1, 1), (200, 255))
    assert load_rgb(encode(la, "PNG"))[0, 0].tolist() == [200, 200, 200]
    pal = Image.new("P", (2, 1))
    pal.putpalette([255, 0, 0, 0, 0, 255] + [0] * 762)
    pal.putpixel((0, 0), 0)
    pal.putpixel((1, 0), 1)
    assert load_rgb(encode(pal, "PNG"))[0].tolist() == [[255, 0, 0], [0, 0, 255]]
    out_t = load_rgb(encode(pal, "PNG", transparency=1))
    assert out_t[0].tolist() == [[255, 0, 0], [0, 0, 0]]


def test_other_modes_decode_to_rgb_uint8():
    cases = {
        "1": encode(Image.new("1", (5, 4), 1), "PNG"),
        "L": encode(Image.new("L", (5, 4), 77), "PNG"),
        "CMYK": encode(Image.new("CMYK", (5, 4), (0, 0, 0, 0)), "JPEG"),
        "BMP": encode(Image.new("RGB", (5, 4), (1, 2, 3)), "BMP"),
        "WEBP": encode(Image.new("RGB", (5, 4), (9, 9, 9)), "WEBP", lossless=True),
        "TIFF": encode(Image.new("RGB", (5, 4), (4, 5, 6)), "TIFF"),
    }
    for name, data in cases.items():
        out = load_rgb(data)
        assert out.shape == (4, 5, 3) and out.dtype == np.uint8 and out.flags["C_CONTIGUOUS"], name
    assert load_rgb(cases["L"])[0, 0].tolist() == [77, 77, 77]
    assert load_rgb(cases["1"])[0, 0].tolist() == [255, 255, 255]
    assert load_rgb(cases["TIFF"])[0, 0].tolist() == [4, 5, 6]
    i32 = Image.fromarray(np.array([[-5, 1000, 70000]], dtype=np.int32))  # mode "I" (32-bit signed)
    assert i32.mode == "I"
    assert load_rgb(encode(i32, "TIFF"))[0, :, 0].tolist() == [0, 3, 255]
    f01 = Image.fromarray(np.array([[0.0, 0.5, 1.0]], dtype=np.float32))
    assert load_rgb(encode(f01, "TIFF"))[0, :, 0].tolist() == [0, 128, 255]
    f255 = Image.fromarray(np.array([[0.0, 100.0, 300.0]], dtype=np.float32))
    assert load_rgb(encode(f255, "TIFF"))[0, :, 0].tolist() == [0, 100, 255]


def test_sources_paths_bytes_and_file_objects(tmp_path):
    data = jpeg(40, 30)
    p = tmp_path / "a.JPG"
    p.write_bytes(data)
    assert probe_size(p) == probe_size(str(p)) == probe_size(data) == probe_size(memoryview(data)) == (40, 30, "JPEG")
    with open(p, "rb") as f:
        assert probe_size(f) == (40, 30, "JPEG")
        assert not f.closed  # callers (the loader) hash the same handle afterwards
        f.seek(0)
        assert hashlib.sha256(f.read()).hexdigest() == hashlib.sha256(data).hexdigest()
    assert load_rgb(p).shape == load_rgb(data).shape == (30, 40, 3)
    assert issubclass(ImageLoadError, ValueError)
    assert "MPO" in ALLOWED_FORMATS  # camera JPEGs with a multi-picture extension are ordinary JPEGs


def test_exif_orientation_is_reported_not_applied():
    exif = Image.Exif()
    exif[0x0112] = 8
    data = encode(Image.new("RGB", (40, 30)), "JPEG", exif=exif.tobytes())
    hdr = probe_image(data)
    assert hdr.orientation == 8 and (hdr.width, hdr.height) == (40, 30)
    assert load_rgb(data).shape == (30, 40, 3)  # stored pixel order kept
    assert probe_image(jpeg()).orientation is None


def test_local_limits_default_are_sane():
    assert LOCAL_LIMITS.max_image_pixels <= 64 * 1024 * 1024
    assert PUBLIC_LIMITS.max_uncompressed_bytes <= 512 * 1024 * 1024


# ============================================================================================ review regressions


def cd_flood(n: int, zip64: bool = False, claimed: int = 7) -> bytes:
    """A small, parseable archive whose central directory repeats one entry ``n`` times.

    The end record *claims* ``claimed`` entries (zipfile ignores that field and walks the directory by size),
    so a count check that trusts it would be bypassed. ``zip64`` wraps it in ZIP64 end records.
    """
    base = make_zip([("a.json", b"{}")], compression=zipfile.ZIP_STORED)
    e = base.rfind(b"PK\x05\x06")
    cd_size, cd_off = struct.unpack_from("<II", base, e + 12)
    body, cd = base[:cd_off], base[cd_off:cd_off + cd_size] * n
    if zip64:
        rec = struct.pack("<4sQ2H2L4Q", b"PK\x06\x06", 44, 45, 45, 0, 0, n, n, len(cd), len(body))
        loc = struct.pack("<4sLQL", b"PK\x06\x07", 0, len(body) + len(cd), 1)
        eocd = struct.pack("<4s4H2LH", b"PK\x05\x06", 0, 0, 0xFFFF, 0xFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0)
        return body + cd + rec + loc + eocd
    return body + cd + struct.pack("<4s4H2LH", b"PK\x05\x06", 0, 0, claimed, claimed, len(cd), len(body), 0)


@pytest.mark.parametrize("zip64", [False, True])
def test_central_directory_flood_rejected_before_zipfile_materialises_it(tmp_path, monkeypatch, zip64):
    """zipfile builds one object per directory entry: a 23 MB flood costs ~220 MB RAM before any count check."""
    data = cd_flood(20_000, zip64=zip64)
    assert len(data) < 1_500_000
    with zipfile.ZipFile(io.BytesIO(cd_flood(40, zip64=zip64))) as z:  # the construction is a valid archive
        assert len(z.infolist()) == 40
    opened: list[int] = []
    real = zipfile.ZipFile

    def spy(*a, **k):
        opened.append(1)
        return real(*a, **k)

    monkeypatch.setattr(archive_mod.zipfile, "ZipFile", spy)
    for src in (data, tmp_path / "flood.zip"):
        if isinstance(src, Path):
            src.write_bytes(data)
        with pytest.raises(ArchiveError) as e:
            safe_extract_zip(src, tmp_path / "d", LIM)
        assert e.value.code == "too_many_members"
    assert opened == []  # rejected from the raw directory walk
    assert listing(tmp_path / "d") == []


@pytest.mark.parametrize("variant", ["plain", "comment", "prefixed", "zip64"])
def test_central_directory_count_agrees_with_zipfile(tmp_path, variant):
    if variant == "zip64":
        data = cd_flood(30, zip64=True)
    else:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            for i in range(30):
                z.writestr(f"d/{i}.json", "{}")
            if variant == "comment":
                z.comment = b"archive comment " * 300
        data = buf.getvalue()
        if variant == "prefixed":  # self-extractor style: bytes before the archive
            data = b"MZ" + bytes(range(256)) * 8 + data
    n = archive_mod._central_directory_count(io.BytesIO(data), 10_000)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        assert n == len(z.infolist()) == 30
    if variant != "zip64":  # (the zip64 fixture repeats one member name: a duplicate_member by design)
        rep = safe_extract_zip(data, tmp_path / "d", LIM)
        assert len(rep.extracted) == 30 and rep.n_members == 30


def test_count_scan_returns_none_for_non_archives():
    assert archive_mod._central_directory_count(io.BytesIO(b"hello"), 10) is None
    assert archive_mod._central_directory_count(io.BytesIO(b"x" * 5000), 10) is None


def dir_link(target: Path, link: Path) -> None:
    """Directory symlink (POSIX) or junction (Windows; needs no privilege)."""
    if os.name == "nt":
        import _winapi

        _winapi.CreateJunction(str(target), str(link))
    else:
        os.symlink(target, link, target_is_directory=True)


def test_preexisting_link_in_destination_is_never_followed(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    dest = tmp_path / "dest"
    dest.mkdir()
    try:
        dir_link(outside, dest / "images")
    except (OSError, ImportError, AttributeError, NotImplementedError):
        pytest.skip("directory links cannot be created on this host")
    with pytest.raises(ArchiveError) as e:
        safe_extract_zip(make_zip([("images/sub/a.jpg", jpeg()), ("ok.json", b"{}")]), dest, LIM)
    assert e.value.code == "path_traversal"
    assert list(outside.iterdir()) == []  # not even the sub/ directory was created through the link


def test_file_in_place_of_a_directory_is_a_conflict(tmp_path):
    dest = tmp_path / "d"
    dest.mkdir()
    (dest / "images").write_bytes(b"not a directory")
    with pytest.raises(ArchiveError) as e:
        safe_extract_zip(make_zip([("images/a.jpg", jpeg())]), dest, LIM)
    assert e.value.code == "extract_conflict"
    assert (dest / "images").read_bytes() == b"not a directory"


def test_directories_differing_only_by_case_extract_identically_on_every_platform(tmp_path):
    data = make_zip([("Images/a.json", b"{}"), ("images/b.json", b"{}"), ("IMAGES/Sub/c.json", b"{}"),
                     ("images/sub/d.json", b"{}")])
    rep = safe_extract_zip(data, tmp_path / "d", LIM)
    assert rep.extracted == ["Images/a.json", "Images/b.json", "Images/Sub/c.json", "Images/Sub/d.json"]
    assert listing(tmp_path / "d") == sorted(rep.extracted)  # the report matches the tree on disk


def test_deep_and_overlong_member_paths_are_skipped(tmp_path):
    deep = "/".join(["d"] * MAX_MEMBER_DEPTH) + "/x.json"  # MAX_MEMBER_DEPTH + 1 components
    long = "/".join(["n" * 100] * 11) + ".json"
    assert len(long) > MAX_MEMBER_NAME_CHARS and long.count("/") + 1 <= MAX_MEMBER_DEPTH
    rep = safe_extract_zip(make_zip([(deep, b"{}"), (long, b"{}"), ("ok.json", b"{}")]), tmp_path / "d", LIM)
    assert rep.extracted == ["ok.json"]
    assert {n for n, _r in rep.skipped} == {deep, long}
    assert [p.name for p in (tmp_path / "d").iterdir()] == ["ok.json"]  # no directories were created


def test_unreadable_archive_path_is_an_archive_error(tmp_path):
    with pytest.raises(ArchiveError) as e:
        safe_extract_zip(tmp_path / "missing.zip", tmp_path / "d", LIM)
    assert e.value.code == "bad_zip"


def test_missing_file_or_directory_is_unreadable_not_corrupt(tmp_path):
    for src in (tmp_path / "missing.jpg", tmp_path):
        for fn in (probe_size, load_rgb):
            with pytest.raises(ImageLoadError) as e:
                fn(src)
            assert e.value.code == "unreadable_image", (src, fn.__name__)


def test_bomb_warning_escalated_to_an_error_is_still_mapped():
    """Under ``-W error`` Pillow raises DecompressionBombWarning; it must not escape as a raw exception."""
    data = png_header_only(9000, 9000)  # above Pillow's warning ceiling, below its hard error
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for fn in (probe_size, load_rgb):
            with pytest.raises(ImageLoadError) as e:
                fn(data)
            assert e.value.code == "image_too_large"


def test_memory_error_is_not_disguised_as_a_corrupt_image(monkeypatch):
    def out_of_memory(*_a, **_k):
        raise MemoryError("simulated")

    monkeypatch.setattr(Image, "open", out_of_memory)
    with pytest.raises(MemoryError):
        load_rgb(b"\xff\xd8\xff")
