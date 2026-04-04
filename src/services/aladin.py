import json
from datetime import datetime
from typing import Optional

import requests
import xml.etree.ElementTree as ET

from src.config.settings import (
    ALADIN_API_KEY,
    ALADIN_BASE_URL,
    ALADIN_BOOK_FIELDS,
    ALADIN_NAMESPACE,
    API_TIMEOUT,
    logger,
)
from src.types import BookData


def fetch_book_by_isbn(isbn: str) -> Optional[BookData]:
    """알라딘 API에��� ISBN으로 도서 정보를 조회한다."""
    url = (
        f"{ALADIN_BASE_URL}?ttbkey={ALADIN_API_KEY}"
        f"&itemIdType=ISBN&ItemId={isbn}&output=xml"
        f"&Version=20131101&OptResult=usedList"
    )

    try:
        response = requests.get(url, timeout=API_TIMEOUT)
        response.raise_for_status()
    except requests.Timeout:
        logger.error("알라딘 API 타임아웃: ISBN=%s", isbn)
        raise
    except requests.RequestException as e:
        logger.error("알라딘 API 요청 실패: %s", e)
        raise

    root = ET.fromstring(response.content)
    items = root.findall(".//ns:item", ALADIN_NAMESPACE)

    if not items:
        logger.info("도서 정보 없음: ISBN=%s", isbn)
        return None

    item = items[0]
    raw = {}
    for field_name in ALADIN_BOOK_FIELDS:
        elem = item.find(f"ns:{field_name}", ALADIN_NAMESPACE)
        raw[field_name] = elem.text if elem is not None and elem.text else "N/A"

    book = BookData.from_dict(raw)
    logger.info("도서 정보 조회 성공: %s", book.title)
    return book


def save_book_to_json(book: BookData, description: str) -> str:
    """도서 정보와 AI 설명을 JSON 파일로 저장한다."""
    current_time = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_name = f"book_description_{current_time}.json"

    data = {**book.to_dict(), "generated_description": description}
    with open(file_name, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)

    logger.info("JSON ��장 완료: %s", file_name)
    return file_name
