"""Bounded, defensive image decoding.

All image decoding in the workbench goes through :func:`load_rgb` (full decode) or :func:`probe_image` /
:func:`probe_size` (header only) so that decompression bombs, oversized images, disallowed containers and
truncated files are rejected with a clear, machine-readable :class:`ImageLoadError` *before* pixels are
materialised.

Method and limits
-----------------
* **Container allow-list.** Pillow is asked to try only the JPEG (incl. MPO camera JPEGs), PNG, BMP, WebP and
  TIFF parsers (``Image.open(..., formats=...)``). Other Pillow plugins (EPS/PostScript, PSD, ICO, GIF, PDF,
  ...) never see the bytes, which removes their parsers from the attack surface. When the restricted open fails,
  the first bytes are compared with a short list of well-known signatures so that e.g. a GIF is reported as
  ``unsupported_format`` rather than as an unreadable file.
* **Size limits before decode.** The header gives the declared dimensions; images whose side or pixel count
  exceeds the per-call limits are rejected (``image_too_large``) without decoding. Pillow's own global
  decompression-bomb guard (``Image.MAX_IMAGE_PIXELS``) is kept as a hard ceiling and its error is reported as
  ``decompression_bomb``.
* **Error codes.** A path that cannot be opened is ``unreadable_image`` (not a statement about content);
  unidentifiable bytes are ``unreadable_image``; decoder/structure failures are ``corrupt_image``. Pillow's
  ``DecompressionBombWarning`` is honoured even when a ``-W error`` filter escalates it (``image_too_large``).
  ``MemoryError`` is deliberately *not* mapped: a genuine out-of-memory condition must stay visible.
* **Truncation.** ``ImageFile.LOAD_TRUNCATED_IMAGES`` is left at Pillow's default (False), so a truncated file
  raises during decode and is reported as ``corrupt_image``. (If another component flips that global flag,
  truncated JPEGs would decode with grey fill; nothing in this repository does.)
* **Pixel normalisation to RGB uint8.** 16-bit greyscale (``I;16*``) keeps the high byte (``v >> 8``);
  32-bit integer greyscale (``I``) is clipped to [0, 65535] and treated the same way; 32-bit float (``F``) is
  scaled by 255 when its finite maximum is <= 1, otherwise clipped to [0, 255]. Images with an alpha channel
  (RGBA, LA, PA, palette/greyscale with a transparency key) are composited onto **black**. Everything else is
  converted with Pillow's standard ``convert("RGB")`` (CMYK, YCbCr, LAB, palette, 1-bit, ...). No per-image
  contrast stretching is applied, so a dark image stays dark (important for drift analysis).
* **Orientation.** EXIF orientation is *reported* by :func:`probe_image` but never applied: pixels are
  returned in stored order, which is the coordinate frame COCO/YOLO boxes are normally expressed in.
* Only the first frame of multi-frame containers (multi-page TIFF, animated WebP, MPO) is decoded.
"""

from __future__ import annotations

import io
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np
from PIL import Image, UnidentifiedImageError

ALLOWED_FORMATS = {"JPEG", "MPO", "PNG", "BMP", "WEBP", "TIFF"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

# Parsers Pillow may try, in this order (speed only). Multi-picture camera JPEGs ("MPO") are produced by the
# JPEG parser itself, so "MPO" is an accepted *result* format but not a separate parser key.
Image.init()
_OPEN_FORMATS = tuple(f for f in ("JPEG", "PNG", "BMP", "WEBP", "TIFF") if f in Image.OPEN)

# Hard global ceiling; per-call limits are tighter.
Image.MAX_IMAGE_PIXELS = 64 * 1024 * 1024

ImageSource = str | Path | bytes | bytearray | memoryview | BinaryIO

# Well-known signatures of formats that are *not* accepted (used only to produce a precise error message).
_UNSUPPORTED_SIGNATURES: tuple[tuple[bytes, str], ...] = (
    (b"GIF87a", "GIF"),
    (b"GIF89a", "GIF"),
    (b"\x00\x00\x01\x00", "ICO"),
    (b"\x00\x00\x02\x00", "CUR"),
    (b"%PDF", "PDF"),
    (b"%!PS", "PostScript/EPS"),
    (b"\xc5\xd0\xd3\xc6", "EPS"),
    (b"8BPS", "PSD"),
    (b"icns", "ICNS"),
    (b"\x00\x00\x00\x0cjP  \r\n\x87\n", "JPEG 2000"),
    (b"\xffO\xffQ", "JPEG 2000 codestream"),
    (b"DDS ", "DDS"),
    (b"qoif", "QOI"),
    (b"\x76\x2f\x31\x01", "OpenEXR"),
    (b"#?RADIANCE", "Radiance HDR"),
    (b"<svg", "SVG"),
    (b"<?xml", "XML/SVG"),
    (b"PK\x03\x04", "ZIP archive"),
)
_UNSUPPORTED_FTYP = {b"heic": "HEIC", b"heix": "HEIC", b"mif1": "HEIF", b"avif": "AVIF", b"avis": "AVIF"}


class ImageLoadError(ValueError):
    """Raised for unreadable, oversized or disallowed images. ``code`` is machine-readable.

    Codes: ``unsupported_format``, ``unreadable_image``, ``corrupt_image``, ``invalid_dimensions``,
    ``image_too_large``, ``decompression_bomb``, ``unsupported_mode``.
    """

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class ImageHeader:
    """Header-only facts about an image (no pixel decode)."""

    width: int
    height: int
    format: str  # Pillow format name, e.g. "JPEG"
    mode: str  # Pillow mode, e.g. "RGB", "I;16"
    orientation: int | None = None  # EXIF orientation tag (1..8) when present and != 1


def is_image_path(path: str | Path) -> bool:
    """True if the file extension is one of the accepted raster image extensions (case-insensitive)."""
    return os.path.splitext(str(path))[1].lower() in IMAGE_EXTENSIONS


def _head_bytes(src: ImageSource, n: int = 32) -> bytes:
    try:
        if isinstance(src, (bytes, bytearray, memoryview)):
            return bytes(src[:n])
        if hasattr(src, "read"):
            fp = src  # type: ignore[assignment]
            pos = fp.tell()  # type: ignore[union-attr]
            try:
                fp.seek(0)  # type: ignore[union-attr]
                return fp.read(n)  # type: ignore[union-attr,no-any-return]
            finally:
                fp.seek(pos)  # type: ignore[union-attr]
        with open(str(src), "rb") as f:
            return f.read(n)
    except (OSError, ValueError):
        return b""


def _sniff_unsupported(head: bytes) -> str | None:
    for sig, name in _UNSUPPORTED_SIGNATURES:
        if head.startswith(sig):
            return name
    if len(head) >= 12 and head[4:8] == b"ftyp" and head[8:12] in _UNSUPPORTED_FTYP:
        return _UNSUPPORTED_FTYP[head[8:12]]
    return None


def _open(src: ImageSource) -> Image.Image:
    """Open ``src`` with only the allowed parsers enabled (header parse only; no decode)."""
    fp: str | BinaryIO
    if isinstance(src, (bytes, bytearray, memoryview)):
        fp = io.BytesIO(bytes(src))
    elif hasattr(src, "read"):
        fp = src  # type: ignore[assignment]
    else:
        fp = str(src)
    try:
        return Image.open(fp, formats=_OPEN_FORMATS)
    except UnidentifiedImageError as e:
        kind = _sniff_unsupported(_head_bytes(src))
        if kind is not None:
            raise ImageLoadError(
                "unsupported_format",
                f"image format {kind} is not allowed (accepted: {', '.join(sorted(ALLOWED_FORMATS))})",
            ) from e
        raise


def _map_error(e: Exception, header_only: bool) -> Exception:
    """Translate a Pillow / OS exception into an :class:`ImageLoadError` (or return it unchanged if unexpected).

    * missing / unreadable path (``FileNotFoundError``, ``PermissionError``, ``IsADirectoryError``) ->
      ``unreadable_image`` (the file could not be read at all; this is not a statement about its content);
    * ``DecompressionBombError`` (declared pixels > 2x the global ceiling) -> ``decompression_bomb``;
    * ``DecompressionBombWarning`` escalated to an exception by a ``-W error`` warnings filter (declared pixels
      above the global ceiling) -> ``image_too_large`` (every configured per-call limit is below that ceiling);
    * unidentifiable content -> ``unreadable_image``; decoder / structure errors -> ``corrupt_image``.
    """
    what = "image header" if header_only else "image"
    if isinstance(e, (FileNotFoundError, PermissionError, IsADirectoryError, NotADirectoryError)):
        return ImageLoadError("unreadable_image", f"cannot read image file: {e}")
    if isinstance(e, Image.DecompressionBombError):
        return ImageLoadError("decompression_bomb", f"{what} rejected as a potential decompression bomb "
                                                    f"(declared pixel count above the hard ceiling): {e}")
    if isinstance(e, Image.DecompressionBombWarning):
        return ImageLoadError("image_too_large", f"{what} exceeds the global pixel ceiling: {e}")
    if isinstance(e, (UnidentifiedImageError, SyntaxError)):
        return ImageLoadError("unreadable_image", f"cannot identify image: {e}")
    if isinstance(e, (OSError, EOFError, ValueError, struct.error, IndexError, ZeroDivisionError, OverflowError)):
        return ImageLoadError("corrupt_image", f"{what} is truncated or corrupt: {e}")
    return e


def probe_image(src: ImageSource) -> ImageHeader:
    """Read only the image header: dimensions, container format, pixel mode and EXIF orientation.

    Raises :class:`ImageLoadError` for disallowed formats, unidentifiable/corrupt headers and headers whose
    declared size trips Pillow's decompression-bomb ceiling. Size limits are *not* applied here (callers
    compare the returned dimensions with their own limits).
    """
    try:
        with _open(src) as im:
            fmt = str(im.format or "").upper()
            if fmt not in ALLOWED_FORMATS:
                raise ImageLoadError("unsupported_format", f"image format {fmt or 'unknown'} is not allowed")
            w, h = int(im.size[0]), int(im.size[1])
            orientation: int | None = None
            if fmt in ("JPEG", "MPO", "WEBP", "TIFF"):
                # EXIF is parsed from bytes already read with the header for these containers (for PNG,
                # Pillow may need to decode the image to reach an eXIf chunk, so PNG is not inspected).
                try:
                    o = im.getexif().get(0x0112)
                    if isinstance(o, int) and 2 <= o <= 8:
                        orientation = o
                except Exception:  # noqa: BLE001 - EXIF is optional metadata; a broken block is not fatal
                    orientation = None
            return ImageHeader(width=w, height=h, format=fmt, mode=str(im.mode), orientation=orientation)
    except ImageLoadError:
        raise
    except Exception as e:
        mapped = _map_error(e, header_only=True)
        if mapped is e:
            raise
        raise mapped from e


def probe_size(src: ImageSource) -> tuple[int, int, str]:
    """Return (width, height, format) by reading only the header (see :func:`probe_image`)."""
    hdr = probe_image(src)
    return hdr.width, hdr.height, hdr.format


def _to_rgb_array(im: Image.Image) -> np.ndarray:
    mode = im.mode
    if mode.startswith("I;16"):
        a16 = np.asarray(im)
        if a16.dtype != np.uint16:
            a16 = a16.astype(np.uint16)
        g = (a16 >> 8).astype(np.uint8)
        return np.ascontiguousarray(np.repeat(g[..., None], 3, axis=-1))
    if mode == "I":
        a32 = np.array(im, dtype=np.int32)
        np.clip(a32, 0, 65535, out=a32)
        a32 >>= 8
        g = a32.astype(np.uint8)
        return np.ascontiguousarray(np.repeat(g[..., None], 3, axis=-1))
    if mode == "F":
        af = np.array(im, dtype=np.float32)
        np.nan_to_num(af, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        if af.size and float(af.max()) <= 1.0:
            af *= 255.0
        np.clip(af, 0.0, 255.0, out=af)
        g = np.rint(af).astype(np.uint8)
        return np.ascontiguousarray(np.repeat(g[..., None], 3, axis=-1))
    has_alpha = mode in ("RGBA", "LA", "PA", "RGBa", "La") or (
        mode in ("P", "L", "RGB") and "transparency" in im.info
    )
    if has_alpha:
        rgba = im.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
        im = Image.alpha_composite(bg, rgba)
    rgb = im if im.mode == "RGB" else im.convert("RGB")
    arr = np.asarray(rgb, dtype=np.uint8)
    return np.ascontiguousarray(arr)


def load_rgb(
    src: ImageSource,
    max_pixels: int = 40 * 1024 * 1024,
    max_side: int = 8192,
) -> np.ndarray:
    """Decode an image to an ``HxWx3 uint8`` RGB array with size limits enforced before decoding.

    See the module docstring for the accepted containers and the pixel normalisation rules.
    """
    try:
        with _open(src) as im:
            fmt = str(im.format or "").upper()
            if fmt not in ALLOWED_FORMATS:
                raise ImageLoadError("unsupported_format", f"image format {fmt or 'unknown'} is not allowed")
            w, h = im.size
            if w <= 0 or h <= 0:
                raise ImageLoadError("invalid_dimensions", f"invalid image dimensions {w}x{h}")
            if w > max_side or h > max_side or w * h > max_pixels:
                raise ImageLoadError(
                    "image_too_large", f"image {w}x{h} exceeds limit ({max_side}px side, {max_pixels} pixels)"
                )
            im.load()
            try:
                return _to_rgb_array(im)
            except ValueError as e:
                raise ImageLoadError("unsupported_mode", f"cannot convert pixel mode {im.mode} to RGB: {e}") from e
    except ImageLoadError:
        raise
    except Exception as e:
        mapped = _map_error(e, header_only=False)
        if mapped is e:
            raise
        raise mapped from e


def to_png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(arr.astype(np.uint8))).save(buf, format="PNG", optimize=False)
    return buf.getvalue()


def to_jpeg_bytes(arr: np.ndarray, quality: int = 90) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(arr.astype(np.uint8))).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def resize_rgb(arr: np.ndarray, width: int, height: int, resample: int = Image.BILINEAR) -> np.ndarray:
    if arr.shape[1] == width and arr.shape[0] == height:
        return arr
    return np.asarray(Image.fromarray(arr).resize((width, height), resample=resample), dtype=np.uint8)


def to_gray_f32(arr: np.ndarray) -> np.ndarray:
    """ITU-R BT.601 luma in [0, 1]."""
    a = arr.astype(np.float32) / 255.0
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
