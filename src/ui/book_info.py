import requests
import streamlit as st

from src.services.aladin import fetch_book_by_isbn, save_book_to_json
from src.services.gemini import generate_book_description


def render_book_info_section() -> None:
    """ISBN 입력 -> 도서 정보 조회 + AI 설명 생성 섹션"""
    isbn = st.text_input("ISBN을 입력하세요 (10자리 또는 13자리 숫자)")
    if not isbn:
        return

    with st.spinner("도서 정보를 조회하고 있습니다..."):
        try:
            book = fetch_book_by_isbn(isbn)
        except requests.Timeout:
            st.error("알라딘 API 요청 시간이 초과되었습니다. 잠시 후 다시 시도해주세요.")
            return
        except requests.RequestException:
            st.error("API 요청 중 오류가 발생했습니다. 잠시 후 다시 시도해주세요.")
            return

    if not book:
        st.warning("도서 정보를 찾을 수 없습니다. ISBN을 확인해주세요.")
        return

    if book.cover and book.cover != "N/A":
        st.image(book.cover, width=200)

    st.markdown(f"**{book.title}** — {book.author}")

    with st.spinner("AI가 책 설명을 생성하고 있습니다..."):
        description = generate_book_description(book)
    st.markdown("**생성된 설명:**")
    st.markdown(description, unsafe_allow_html=False)

    file_name = save_book_to_json(book, description)
    st.success(f"설명이 {file_name}에 저장되었습니다.")
