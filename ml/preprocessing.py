"""
PantryPal — Image Validation & Preprocessing
============================================

Handles real-world mobile uploads safely:
- Magic-byte file validation (never trusts file extensions alone)
- Server-side size enforcement
- iPhone HEIC / HEIF decoding via ``pillow-heif`` when available
- EXIF orientation auto-correction
- Full metadata & GPS stripping for user privacy
- Resize to 224x224 and ImageNet normalization for CNN inference
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import BinaryIO, Final

import numpy as np
import torch
from PIL import Image, ImageOps, UnidentifiedImageError

import config

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
    HEIF_SUPPORTED: bool = True
except ImportError:  # pragma: no cover - optional at runtime if not installed
    HEIF_SUPPORTED = False


IMAGE_SIZE: Final[tuple[int, int]] = (224, 224)
IMAGENET_MEAN: Final[tuple[float, float, float]] = (0.485, 0.456, 0.406)
IMAGENET_STD: Final[tuple[float, float, float]] = (0.229, 0.224, 0.225)

# ISO Base Media File Format brands used by HEIC / HEIF containers
_HEIF_BRANDS: Final[frozenset[bytes]] = frozenset(
    {b"heic", b"heix", b"hevc", b"hevx", b"heim", b"heis", b"mif1", b"msf1"}
)


def _read_bytes(source: bytes | bytearray | Path | str | BinaryIO) -> bytes:
    """Read raw bytes from a path, buffer, stream, or bytes-like object."""
    if isinstance(source, (bytes, bytearray)):
        return bytes(source)
    if isinstance(source, (str, Path)):
        return Path(source).read_bytes()
    if hasattr(source, "read"):
        pos = source.tell() if hasattr(source, "tell") else None
        if hasattr(source, "seek"):
            source.seek(0)
        data = source.read()
        if pos is not None and hasattr(source, "seek"):
            source.seek(pos)
        return data
    raise TypeError(f"Unsupported image source type: {type(source).__name__}")


def detect_image_format(data: bytes) -> str | None:
    """Detect image format strictly from magic bytes.

    Returns one of ``"jpeg"``, ``"png"``, ``"webp"``, ``"heic"``, or
    ``None`` if the header does not match an allowed image format.
    """
    if len(data) < 12:
        return None

    # JPEG: FF D8 FF
    if data[:3] == b"\xff\xd8\xff":
        return "jpeg"

    # PNG: 89 50 4E 47 0D 0A 1A 0A
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"

    # WEBP: RIFF <4 bytes> WEBP
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"

    # HEIC / HEIF: <4-byte box size> 'ftyp' <4-byte brand>
    if data[4:8] == b"ftyp" and data[8:12] in _HEIF_BRANDS:
        return "heic"

    return None


def validate_image(
    file_obj: bytes | bytearray | Path | str | BinaryIO,
    max_bytes: int = config.MAX_CONTENT_LENGTH,
) -> tuple[bool, str]:
    """Validate an uploaded image by content (magic bytes) and size.

    Parameters
    ----------
    file_obj : bytes | Path | str | BinaryIO
        Image payload or file-like object (e.g. Flask ``FileStorage.stream``).
    max_bytes : int
        Maximum permitted payload size in bytes.

    Returns
    -------
    tuple[bool, str]
        ``(True, detected_format)`` when valid, or ``(False, error_message)``.
    """
    try:
        data = _read_bytes(file_obj)
    except (OSError, TypeError) as exc:
        return False, f"Unable to read uploaded file: {exc}"

    if not data:
        return False, "Uploaded file is empty."

    if len(data) > max_bytes:
        max_mb = max_bytes / (1024 * 1024)
        return False, f"File exceeds the {max_mb:.0f} MB size limit."

    fmt = detect_image_format(data)
    if fmt is None:
        return (
            False,
            "Unsupported or invalid image content. Allowed formats: JPEG, PNG, WEBP, HEIC.",
        )

    if fmt == "heic" and not HEIF_SUPPORTED:
        return (
            False,
            "HEIC/HEIF image detected, but pillow-heif is not installed on the server.",
        )

    try:
        with Image.open(io.BytesIO(data)) as img:
            img.verify()
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        return False, f"Corrupted or unreadable image data: {exc}"

    return True, fmt


def strip_metadata_and_orient(img: Image.Image) -> Image.Image:
    """Apply EXIF orientation and strip all metadata (including GPS tags).

    Creates a fresh RGB ``Image`` from raw pixel data so no EXIF, XMP,
    ICC, or location tags survive into memory or disk.
    """
    oriented = ImageOps.exif_transpose(img)
    rgb = oriented.convert("RGB")
    clean = Image.new("RGB", rgb.size)
    clean.paste(rgb)
    return clean


def load_clean_pil_image(
    source: bytes | bytearray | Path | str | BinaryIO,
    *,
    max_side: int | None = 1024,
) -> Image.Image:
    """Validate, orient, and metadata-strip an image while preserving detail.

    Optionally downscales only if ``max(width, height) > max_side`` so
    multi-ingredient photos retain sharp small objects for region cropping.
    """
    data = _read_bytes(source)
    is_valid, detail = validate_image(data)
    if not is_valid:
        raise ValueError(detail)

    with Image.open(io.BytesIO(data)) as raw_img:
        clean_img = strip_metadata_and_orient(raw_img)
        if max_side is not None and max(clean_img.size) > max_side:
            clean_img.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
    return clean_img


def preprocess_pil_image(
    source: bytes | bytearray | Path | str | BinaryIO,
    size: tuple[int, int] = IMAGE_SIZE,
) -> Image.Image:
    """Validate, orient, metadata-strip, and resize an image to ``size``."""
    clean_img = load_clean_pil_image(source, max_side=None)
    return clean_img.resize(size, Image.Resampling.BILINEAR)


def pil_to_tensor(
    pil_img: Image.Image,
    *,
    size: tuple[int, int] = IMAGE_SIZE,
    add_batch_dim: bool = False,
) -> torch.Tensor:
    """Resize a clean PIL RGB image and normalize into an ImageNet tensor."""
    resized = pil_img if pil_img.size == size else pil_img.resize(size, Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0  # (H, W, 3)
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32)
    std = np.asarray(IMAGENET_STD, dtype=np.float32)
    normalized = (arr - mean) / std
    chw = np.transpose(normalized, (2, 0, 1))  # (3, H, W)

    tensor = torch.from_numpy(np.ascontiguousarray(chw))
    if add_batch_dim:
        tensor = tensor.unsqueeze(0)
    return tensor


def preprocess_image(
    source: bytes | bytearray | Path | str | BinaryIO,
    *,
    size: tuple[int, int] = IMAGE_SIZE,
    add_batch_dim: bool = True,
) -> torch.Tensor:
    """Preprocess an image into an ImageNet-normalized ``torch.Tensor``.

    Parameters
    ----------
    source : bytes | Path | str | BinaryIO
        Input image bytes, path, or stream.
    size : tuple[int, int]
        Target spatial resolution ``(width, height)`` (default ``(224, 224)``).
    add_batch_dim : bool
        If ``True`` (default), returns shape ``(1, 3, H, W)``; otherwise
        returns ``(3, H, W)``.
    """
    pil_img = preprocess_pil_image(source, size=size)
    return pil_to_tensor(pil_img, size=size, add_batch_dim=add_batch_dim)
