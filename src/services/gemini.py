from typing import Optional

import google.generativeai as genai
from PIL import Image

from src.config.prompts import BOOK_DESCRIPTION_PROMPT, QUALITY_EVALUATION_PROMPT
from src.config.settings import GEMINI_API_KEY, GEMINI_MODEL, logger


def _get_model() -> genai.GenerativeModel:
    return genai.GenerativeModel(GEMINI_MODEL)


def init_gemini() -> None:
    """Gemini API를 초기화한다. 앱 시작 시 1회 호출."""
    genai.configure(api_key=GEMINI_API_KEY)


def generate_book_description(book_data: dict) -> str:
    """도서 정보를 바탕으로 AI 설명을 생성한다."""
    prompt = BOOK_DESCRIPTION_PROMPT.format(**book_data)

    try:
        response = _get_model().generate_content(prompt)
        logger.info("책 설명 생성 완료")
        return response.text
    except Exception as e:
        logger.error("Gemini 책 설명 생성 실패: %s", e)
        return "설명 생성 중 오류가 발생했습니다. 잠시 후 다시 시도해주세요."


def evaluate_book_quality(
    front_cover: Image.Image,
    back_cover: Image.Image,
    spine: Image.Image,
    page_edges: Image.Image,
) -> str:
    """4장의 이미지를 Gemini Vision에 전달하여 품질 등급을 평가한다."""
    try:
        response = _get_model().generate_content(
            [QUALITY_EVALUATION_PROMPT, front_cover, back_cover, spine, page_edges]
        )
        logger.info("품질 평가 생성 완료")
        return response.text
    except Exception as e:
        logger.error("Gemini 품질 평가 실패: %s", e)
        return "품질 평가 중 오류가 발생했습니다. 잠시 후 다시 시도해주세요."
