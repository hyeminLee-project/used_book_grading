from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from PIL import Image

from src.types import BookImages, DetectionResult


@pytest.fixture
def sample_image():
    return Image.new("RGB", (640, 480), color="white")


@pytest.fixture
def book_images(sample_image):
    return BookImages(
        front_cover=sample_image,
        back_cover=sample_image,
        spine=sample_image,
        page_edges=sample_image,
    )


def _make_mock_box(cls_id: int, conf: float, xyxy: list[float]):
    box = MagicMock()
    box.cls = [cls_id]
    box.conf = [conf]
    box.xyxy = [MagicMock(tolist=MagicMock(return_value=xyxy))]
    return box


def _make_mock_result(boxes):
    result = MagicMock()
    result.boxes = boxes
    return result


class TestDetect:
    @patch("src.models.detector._load_model")
    def test_detects_book(self, mock_load):
        from src.models.detector import detect

        mock_model = MagicMock()
        mock_model.names = {73: "book"}
        book_box = _make_mock_box(73, 0.92, [10, 10, 200, 300])
        mock_model.return_value = [_make_mock_result([book_box])]
        mock_load.return_value = mock_model

        result = detect(Image.new("RGB", (640, 480)))

        assert isinstance(result, DetectionResult)
        assert result.book_detected is True
        assert result.book_count == 1
        assert result.book_confidence == pytest.approx(0.92)
        assert "book" in result.detected_classes

    @patch("src.models.detector._load_model")
    def test_no_book_detected(self, mock_load):
        from src.models.detector import detect

        mock_model = MagicMock()
        mock_model.names = {0: "person"}
        person_box = _make_mock_box(0, 0.85, [50, 50, 150, 300])
        mock_model.return_value = [_make_mock_result([person_box])]
        mock_load.return_value = mock_model

        result = detect(Image.new("RGB", (640, 480)))

        assert result.book_detected is False
        assert result.book_count == 0
        assert "person" in result.detected_classes

    @patch("src.models.detector._load_model")
    def test_multiple_books(self, mock_load):
        from src.models.detector import detect

        mock_model = MagicMock()
        mock_model.names = {73: "book"}
        box1 = _make_mock_box(73, 0.90, [10, 10, 200, 300])
        box2 = _make_mock_box(73, 0.95, [220, 10, 400, 300])
        mock_model.return_value = [_make_mock_result([box1, box2])]
        mock_load.return_value = mock_model

        result = detect(Image.new("RGB", (640, 480)))

        assert result.book_count == 2
        assert result.book_confidence == pytest.approx(0.95)
        assert result.total_objects == 2

    @patch("src.models.detector._load_model")
    def test_empty_detection(self, mock_load):
        from src.models.detector import detect

        mock_model = MagicMock()
        mock_model.names = {}
        mock_model.return_value = [_make_mock_result([])]
        mock_load.return_value = mock_model

        result = detect(Image.new("RGB", (640, 480)))

        assert result.book_detected is False
        assert result.total_objects == 0
        assert result.detected_classes == []


class TestDetectAll:
    @patch("src.models.detector._load_model")
    def test_returns_results_for_all_images(self, mock_load, book_images):
        from src.models.detector import detect_all

        mock_model = MagicMock()
        mock_model.names = {73: "book"}
        book_box = _make_mock_box(73, 0.90, [10, 10, 200, 300])
        mock_model.return_value = [_make_mock_result([book_box])]
        mock_load.return_value = mock_model

        results = detect_all(book_images)

        assert len(results) == 4
        assert set(results.keys()) == {"front_cover", "back_cover", "spine", "page_edges"}
        assert all(isinstance(r, DetectionResult) for r in results.values())
