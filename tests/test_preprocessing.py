"""Tests for image validation, EXIF handling, metadata stripping, and resizing."""

from __future__ import annotations

import io
from pathlib import Path

import torch
from PIL import Image

from ml.preprocessing import (
    detect_image_format,
    preprocess_image,
    preprocess_pil_image,
    validate_image,
)


def test_validate_valid_jpeg(jpeg_bytes):
    ok, fmt = validate_image(jpeg_bytes)
    assert ok is True
    assert fmt == "jpeg"


def test_validate_valid_png(png_bytes):
    ok, fmt = validate_image(png_bytes)
    assert ok is True
    assert fmt == "png"


def test_validate_valid_webp(webp_bytes):
    ok, fmt = validate_image(webp_bytes)
    assert ok is True
    assert fmt == "webp"


def test_validate_invalid_file():
    ok, msg = validate_image(b"<html><body>Not an image</body></html>")
    assert ok is False
    assert "Unsupported" in msg


def test_validate_too_large(jpeg_bytes):
    ok, msg = validate_image(jpeg_bytes, max_bytes=50)
    assert ok is False
    assert "limit" in msg.lower()


def test_image_resize(jpeg_bytes):
    pil_img = preprocess_pil_image(jpeg_bytes)
    assert pil_img.size == (224, 224)

    tensor = preprocess_image(jpeg_bytes)
    assert isinstance(tensor, torch.Tensor)
    assert tensor.shape == (1, 3, 224, 224)


def test_validate_by_content_not_extension(tmp_path: Path, jpeg_bytes):
    # A file with .txt extension containing valid JPEG bytes must be accepted
    disguised_valid = tmp_path / "photo.txt"
    disguised_valid.write_bytes(jpeg_bytes)
    ok, fmt = validate_image(disguised_valid)
    assert ok is True
    assert fmt == "jpeg"

    # A file with .jpg extension containing plain text must be rejected
    disguised_invalid = tmp_path / "malicious.jpg"
    disguised_invalid.write_bytes(b"echo pwned")
    ok2, _ = validate_image(disguised_invalid)
    assert ok2 is False
    assert detect_image_format(disguised_invalid.read_bytes()) is None


def test_exif_orientation_and_metadata_stripping():
    # Build a non-square image with EXIF Orientation=6 (90° CW) and camera Make/Software tags
    img = Image.new("RGB", (40, 20), color=(120, 180, 90))
    exif = Image.Exif()
    exif[0x0112] = 6  # Orientation = Rotate 90 CW
    exif[0x010F] = "TestPhone"
    exif[0x0131] = "TestCam 1.0"
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif)

    cleaned = preprocess_pil_image(buf.getvalue())
    assert cleaned.size == (224, 224)
    assert len(cleaned.getexif()) == 0
    assert "exif" not in cleaned.info
