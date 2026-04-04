import streamlit as st

from src.config.settings import GEMINI_API_KEY, ALADIN_API_KEY
from src.services.gemini import init_gemini
from src.ui.book_info import render_book_info_section
from src.ui.grading import render_grading_section


def main():
    st.set_page_config(page_title="중고 서적 평가 시스템", page_icon="📚")
    st.title("📚 중고 서적 상태 평가 시스템")

    if not GEMINI_API_KEY or not ALADIN_API_KEY:
        st.error("API 키가 설정되지 않았습니다. .env 파일을 확인해주세요.")
        return

    init_gemini()

    col1, col2 = st.columns(2)
    with col1:
        if st.button("📚 책 정보 조회", key="book_info_button", use_container_width=True):
            st.session_state["mode"] = "book_info"
    with col2:
        if st.button("⭐ 판매 등급 판정", key="grade_button", use_container_width=True):
            st.session_state["mode"] = "grading"

    mode = st.session_state.get("mode")

    if mode == "book_info":
        render_book_info_section()
    elif mode == "grading":
        render_grading_section()


if __name__ == "__main__":
    main()
