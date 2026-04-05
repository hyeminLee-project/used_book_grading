import google.generativeai as genai
from google.api_core.exceptions import GoogleAPIError

from src.config.prompts import BOOK_DESCRIPTION_PROMPT, QUALITY_EVALUATION_PROMPT
from src.config.settings import GEMINI_API_KEY, GEMINI_MODEL, logger
from src.types import BookData, BookImages


def _get_model() -> genai.GenerativeModel:
    return genai.GenerativeModel(GEMINI_MODEL)


def init_gemini() -> None:
    """Gemini API를 초기화한다. 앱 시작 시 1회 호출."""
    genai.configure(api_key=GEMINI_API_KEY)


def generate_book_description(book: BookData) -> str:
    """도서 정보를 바탕으로 AI 설명을 생성한다."""
    prompt = BOOK_DESCRIPTION_PROMPT.format(**book.to_dict())

    try:
        response = _get_model().generate_content(prompt)
        logger.info("책 설명 생성 완료")
        return response.text
    except (GoogleAPIError, ValueError) as e:
        logger.error("Gemini 책 설명 생성 실패: %s", e)
        return "설명 생성 중 오류가 발생했습니다. 잠시 후 다시 시도해주세요."


def evaluate_book_quality(images: BookImages) -> str:
    """4장의 이미��를 Gemini Vision에 전달하여 ���질 등급을 평가한다."""
    try:
        response = _get_model().generate_content(
            [QUALITY_EVALUATION_PROMPT, *images.as_list()]
        )
        logger.info("품질 평가 생성 완료")
        return response.text
    except (GoogleAPIError, ValueError) as e:
        logger.error("Gemini 품질 평가 실패: %s", e)
        return "품질 평가 중 오류가 발생했습니다. 잠시 후 다시 시도해주세요."
