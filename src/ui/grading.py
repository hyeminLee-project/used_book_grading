import streamlit as st
from PIL import Image

from src.models.detector import detect_all
from src.services.gemini import evaluate_book_quality

PART_LABELS = {
    "front_cover": "앞표지",
    "back_cover": "뒷표지",
    "spine": "책등",
    "page_edges": "책배",
}


def render_grading_section() -> None:
    """이미지 업로드 → YOLO 탐지 → Gemini 품질 평가 섹션"""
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

    st.success("이미지가 모두 업로드되었습니다.")

    img_front = Image.open(front_file)
    img_back = Image.open(back_file)
    img_spine = Image.open(spine_file)
    img_edges = Image.open(edges_file)

    # YOLO 객체 탐지
    with st.spinner("YOLO 객체 탐지 중..."):
        results = detect_all(img_front, img_back, img_spine, img_edges)

    # 탐지 결과 표시
    _render_detection_results(results)

    # 탐지 통계
    _render_detection_stats(results)

    # Gemini Vision 품질 평가
    with st.spinner("Gemini AI가 품질을 평가하고 있습니다..."):
        quality_result = evaluate_book_quality(
            img_front, img_back, img_spine, img_edges
        )

    st.divider()
    st.subheader("품질 평가 결과")
    st.markdown(quality_result)


def _render_detection_results(results: dict) -> None:
    """탐지된 이미지를 2x2 그리드로 표시한다."""
    col1, col2 = st.columns(2)
    items = list(results.items())

    with col1:
        for key, det in items[:2]:
            st.image(det.annotated_image, caption=f"{PART_LABELS[key]} 탐지 결과")
    with col2:
        for key, det in items[2:]:
            st.image(det.annotated_image, caption=f"{PART_LABELS[key]} 탐지 결과")


def _render_detection_stats(results: dict) -> None:
    """탐지 통계를 표시한다."""
    st.divider()
    st.subheader("탐지 통계")

    cols = st.columns(4)
    for i, (key, det) in enumerate(results.items()):
        with cols[i]:
            label = PART_LABELS[key]
            book_icon = "✅" if det.book_detected else "❌"
            st.metric(label, f"{book_icon} 책 탐지")
            if det.book_detected:
                st.caption(f"신뢰도: {det.book_confidence:.0%}")
            if det.detected_classes:
                st.caption(f"탐지 객체: {', '.join(det.detected_classes)}")
