import json
import re
from datetime import datetime
from pathlib import Path
from typing import Optional

import defusedxml.ElementTree as ET
import requests

from src.config.settings import (
    ALADIN_API_KEY,
    ALADIN_BASE_URL,
    ALADIN_BOOK_FIELDS,
    ALADIN_NAMESPACE,
    API_TIMEOUT,
    logger,
)
from src.types import BookData

_ISBN_PATTERN = re.compile(r"^\d{10}(\d{3})?$")
_OUTPUT_DIR = Path("output")


def fetch_book_by_isbn(isbn: str) -> Optional[BookData]:
    """알라딘 API에서 ISBN으로 도서 정보를 조회한다."""
    isbn = isbn.strip().replace("-", "")
    if not _ISBN_PATTERN.match(isbn):
        logger.warning("유효하지 않은 ISBN 형식: %s", isbn)
        return None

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
    _OUTPUT_DIR.mkdir(exist_ok=True)

    current_time = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_path = _OUTPUT_DIR / f"book_description_{current_time}.json"

    data = {**book.to_dict(), "generated_description": description}
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)

    logger.info("JSON 저장 완료: %s", file_path)
    return str(file_path)
