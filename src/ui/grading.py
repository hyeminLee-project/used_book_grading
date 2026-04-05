from typing import Optional

import streamlit as st
from PIL import Image

from src.models.detector import detect_all
from src.services.gemini import evaluate_book_quality
from src.types import BookImages

ALLOWED_SIGNATURES = {
    b"\xff\xd8\xff": "JPEG",
    b"\x89PNG": "PNG",
}
MAX_IMAGE_SIZE = 10 * 1024 * 1024  # 10MB


def _validate_image(uploaded_file, label: str) -> Optional[Image.Image]:
    """업로드된 파일의 매직바이트와 크기를 검증한다."""
    if uploaded_file.size > MAX_IMAGE_SIZE:
        st.error(f"{label}: 파일 크기가 10MB를 초과합니다.")
        return None

    header = uploaded_file.read(4)
    uploaded_file.seek(0)

    is_valid = any(header.startswith(sig) for sig in ALLOWED_SIGNATURES)
    if not is_valid:
        st.error(f"{label}: 유효하지 않은 이미지 파일입니다. JPG 또는 PNG만 지원합니다.")
        return None

    return Image.open(uploaded_file)


def render_grading_section() -> None:
    """이미지 업로드 -> YOLO 탐지 -> Gemini 품질 평가 섹션"""
    st.write("판매 등급 판정을 위해 4장의 이미지를 업로드하세요.")

    col_a, col_b = st.columns(2)
    with col_a:
        front_file = st.file_uploader("앞표지", type=["jpg", "png", "jpeg"])
        spine_file = st.file_uploader("책등", type=["jpg", "png", "jpeg"])
    with col_b:
        back_file = st.file_uploader("뒷표지", type=["jpg", "png", "jpeg"])
        edges_file = st.file_uploader("책배", type=["jpg", "png", "jpeg"])

    if not all([front_file, back_file, spine_file, edges_file]):
        st.warning("4장의 이미지를 모두 업로드해 주세요.")
        return

    # 매직바이트 + 크기 검증
    img_front = _validate_image(front_file, "앞표지")
    img_back = _validate_image(back_file, "뒷표지")
    img_spine = _validate_image(spine_file, "책등")
    img_edges = _validate_image(edges_file, "책배")

    if not all([img_front, img_back, img_spine, img_edges]):
        return

    st.success("이미지가 모두 업로드되었습니다.")

    images = BookImages(
        front_cover=img_front,
        back_cover=img_back,
        spine=img_spine,
        page_edges=img_edges,
    )

    # YOLO 객체 탐지
    with st.spinner("YOLO 객체 탐지 중..."):
        results = detect_all(images)

    _render_detection_results(results)
    _render_detection_stats(results)

    # Gemini Vision 품질 평가
    with st.spinner("Gemini AI가 품질을 평가하고 있습니다..."):
        quality_result = evaluate_book_quality(images)

    st.divider()
    st.subheader("품질 평가 결과")
    # unsafe_allow_html=False가 기본값이므로 스크립트 삽입 방지됨
    st.markdown(quality_result, unsafe_allow_html=False)


def _render_detection_results(results: dict) -> None:
    """탐지된 이미지를 2x2 그리드로 표시한다."""
    labels_ko = BookImages.labels_ko()
    col1, col2 = st.columns(2)
    items = list(results.items())

    with col1:
        for key, det in items[:2]:
            st.image(det.annotated_image, caption=f"{labels_ko[key]} 탐지 결과")
    with col2:
        for key, det in items[2:]:
            st.image(det.annotated_image, caption=f"{labels_ko[key]} 탐지 결과")


def _render_detection_stats(results: dict) -> None:
    """탐지 통계를 표시한다."""
    labels_ko = BookImages.labels_ko()
    st.divider()
    st.subheader("탐지 통계")

    cols = st.columns(4)
    for i, (key, det) in enumerate(results.items()):
        with cols[i]:
            label = labels_ko[key]
            icon = "✅" if det.book_detected else "❌"
            st.metric(label, f"{icon} 책 탐지")
            if det.book_detected:
                st.caption(f"신뢰도: {det.book_confidence:.0%}")
            if det.detected_classes:
                st.caption(f"탐지 객체: {', '.join(det.detected_classes)}")
