import io
from typing import Optional

import pytest
from PIL import Image

from src.ui.grading import ALLOWED_SIGNATURES, MAX_IMAGE_SIZE, _validate_image


def _make_upload_file(content: bytes, size: Optional[int] = None):
    """st.file_uploader 반환 객체를 모방하는 mock 생성."""
    buf = io.BytesIO(content)
    buf.size = size if size is not None else len(content)
    buf.name = "test.jpg"
    return buf


def _make_jpeg_bytes() -> bytes:
    img = Image.new("RGB", (10, 10), color="red")
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def _make_png_bytes() -> bytes:
    img = Image.new("RGB", (10, 10), color="blue")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class TestValidateImage:
    def test_accepts_valid_jpeg(self):
        upload = _make_upload_file(_make_jpeg_bytes())
        result = _validate_image(upload, "앞표지")
        assert result is not None
        assert isinstance(result, Image.Image)

    def test_accepts_valid_png(self):
        upload = _make_upload_file(_make_png_bytes())
        result = _validate_image(upload, "앞표지")
        assert result is not None

    def test_rejects_oversized_file(self):
        upload = _make_upload_file(_make_jpeg_bytes(), size=MAX_IMAGE_SIZE + 1)
        result = _validate_image(upload, "앞표지")
        assert result is None

    def test_rejects_invalid_signature(self):
        fake_content = b"GIF89a" + b"\x00" * 100
        upload = _make_upload_file(fake_content)
        result = _validate_image(upload, "앞표지")
        assert result is None

    def test_rejects_empty_file(self):
        upload = _make_upload_file(b"")
        result = _validate_image(upload, "앞표지")
        assert result is None

    def test_file_size_boundary(self):
        content = _make_jpeg_bytes()
        upload_exact = _make_upload_file(content, size=MAX_IMAGE_SIZE)
        result = _validate_image(upload_exact, "앞표지")
        assert result is not None
