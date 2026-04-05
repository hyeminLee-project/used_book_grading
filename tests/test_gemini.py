from unittest.mock import MagicMock, patch

import pytest

from src.services.gemini import (
    evaluate_book_quality,
    generate_book_description,
    init_gemini,
)
from src.types import BookData, BookImages


@pytest.fixture
def book():
    return BookData(title="테스트 책", author="테스트 저자", pubDate="2024-01-01")


@pytest.fixture
def book_images():
    from PIL import Image

    img = Image.new("RGB", (100, 100), color="white")
    return BookImages(
        front_cover=img,
        back_cover=img,
        spine=img,
        page_edges=img,
    )


class TestInitGemini:
    @patch("src.services.gemini.genai")
    def test_configures_api_key(self, mock_genai):
        init_gemini()
        mock_genai.configure.assert_called_once()


class TestGenerateBookDescription:
    @patch("src.services.gemini._get_model")
    def test_returns_generated_text(self, mock_get_model, book):
        mock_model = MagicMock()
        mock_model.generate_content.return_value.text = "AI가 생성한 설명"
        mock_get_model.return_value = mock_model

        result = generate_book_description(book)

        assert result == "AI가 생성한 설명"
        mock_model.generate_content.assert_called_once()

    @patch("src.services.gemini._get_model")
    def test_returns_fallback_on_api_error(self, mock_get_model, book):
        from google.api_core.exceptions import GoogleAPIError

        mock_model = MagicMock()
        mock_model.generate_content.side_effect = GoogleAPIError("API 오류")
        mock_get_model.return_value = mock_model

        result = generate_book_description(book)

        assert "오류가 발생했습니다" in result

    @patch("src.services.gemini._get_model")
    def test_returns_fallback_on_value_error(self, mock_get_model, book):
        mock_model = MagicMock()
        mock_model.generate_content.side_effect = ValueError("잘못된 입력")
        mock_get_model.return_value = mock_model

        result = generate_book_description(book)

        assert "오류가 발생했습니다" in result


class TestEvaluateBookQuality:
    @patch("src.services.gemini._get_model")
    def test_returns_evaluation_text(self, mock_get_model, book_images):
        mock_model = MagicMock()
        mock_model.generate_content.return_value.text = "## 품질 등급: 상"
        mock_get_model.return_value = mock_model

        result = evaluate_book_quality(book_images)

        assert "품질 등급" in result
        call_args = mock_model.generate_content.call_args[0][0]
        assert len(call_args) == 5  # prompt + 4 images

    @patch("src.services.gemini._get_model")
    def test_returns_fallback_on_api_error(self, mock_get_model, book_images):
        from google.api_core.exceptions import GoogleAPIError

        mock_model = MagicMock()
        mock_model.generate_content.side_effect = GoogleAPIError("API 오류")
        mock_get_model.return_value = mock_model

        result = evaluate_book_quality(book_images)

        assert "오류가 발생했습니다" in result
