import numpy as np
import streamlit as st
from PIL import Image, ImageDraw
from ultralytics import YOLO

from src.config.settings import (
    YOLO_CONFIDENCE_THRESHOLD,
    YOLO_MODEL_PATH,
    logger,
)
from src.types import BookImages, DetectionResult

BOOK_CLASS_ID = 73  # "book" in COCO


@st.cache_resource
def _load_model() -> YOLO:
    logger.info("YOLO 모델 ���드 중: %s", YOLO_MODEL_PATH)
    return YOLO(YOLO_MODEL_PATH)


def detect(image: Image.Image) -> DetectionResult:
    """이미지에서 객체를 탐지하고 결과를 반환한다."""
    model = _load_model()
    image_np = np.array(image)

    results = model(image_np, conf=YOLO_CONFIDENCE_THRESHOLD, verbose=False)
    result = results[0]

    boxes = result.boxes
    total_objects = len(boxes)
    detected_classes = []
    book_detected = False
    book_confidence = 0.0
    book_count = 0

    for box in boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        cls_name = model.names[cls_id]
        detected_classes.append(cls_name)

        if cls_id == BOOK_CLASS_ID:
            book_detected = True
            book_count += 1
            book_confidence = max(book_confidence, conf)

    annotated = _annotate_image(image.copy(), result, model.names)

    logger.info(
        "탐지 완료: 총 %d개 객체, 책 %d권 (conf=%.2f)",
        total_objects, book_count, book_confidence,
    )

    return DetectionResult(
        annotated_image=annotated,
        book_detected=book_detected,
        book_confidence=book_confidence,
        book_count=book_count,
        total_objects=total_objects,
        detected_classes=detected_classes,
    )


def _annotate_image(
    image: Image.Image,
    result,
    class_names: dict,
) -> Image.Image:
    """바운딩 박스와 라벨을 이미지 위에 그린다."""
    draw = ImageDraw.Draw(image)

    for box in result.boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        cls_name = class_names[cls_id]
        x1, y1, x2, y2 = box.xyxy[0].tolist()

        color = "#00CC66" if cls_id == BOOK_CLASS_ID else "#FF4444"
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)

        label = f"{cls_name} {conf:.0%}"
        bbox = draw.textbbox((x1, y1), label)
        draw.rectangle([bbox[0] - 2, bbox[1] - 2, bbox[2] + 2, bbox[3] + 2], fill=color)
        draw.text((x1, y1), label, fill="white")

    return image


def detect_all(images: BookImages) -> dict[str, DetectionResult]:
    """4장의 이미지를 한번에 탐지한다."""
    return {
        label: detect(img)
        for label, img in zip(images.labels(), images.as_list())
    }
