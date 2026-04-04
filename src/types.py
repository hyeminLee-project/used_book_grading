"""공유 타입 정의 — cushionflow의 lib/types.ts, medproof의 types.h에 대응"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from PIL import Image


class QualityGrade(str, Enum):
    """도서 품질 등급"""
    BEST = "최상"
    GOOD = "상"
    FAIR = "중"
    REJECTED = "매입불가"


@dataclass
class BookData:
    """알라딘 API에서 조회한 도서 정보"""
    title: str = "N/A"
    author: str = "N/A"
    pubDate: str = "N/A"
    description: str = "N/A"
    isbn: str = "N/A"
    isbn13: str = "N/A"
    priceSales: str = "N/A"
    priceStandard: str = "N/A"
    publisher: str = "N/A"
    cover: str = "N/A"
    salesPoint: str = "N/A"
    customerReviewRank: str = "N/A"

    def to_dict(self) -> dict:
        from dataclasses import asdict
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "BookData":
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in data.items() if k in valid_fields})


@dataclass
class DetectionResult:
    """단일 이미지의 YOLO 탐지 결과"""
    annotated_image: Image.Image
    book_detected: bool = False
    book_confidence: float = 0.0
    book_count: int = 0
    total_objects: int = 0
    detected_classes: list[str] = field(default_factory=list)


@dataclass
class BookImages:
    """4장의 도서 이미지 세트"""
    front_cover: Image.Image
    back_cover: Image.Image
    spine: Image.Image
    page_edges: Image.Image

    def as_list(self) -> list[Image.Image]:
        return [self.front_cover, self.back_cover, self.spine, self.page_edges]

    @staticmethod
    def labels() -> list[str]:
        return ["front_cover", "back_cover", "spine", "page_edges"]

    @staticmethod
    def labels_ko() -> dict[str, str]:
        return {
            "front_cover": "앞표지",
            "back_cover": "뒷표지",
            "spine": "책등",
            "page_edges": "책배",
        }
