import google.generativeai as genai
import streamlit as st
from PIL import Image
import numpy as np
import requests
import xml.etree.ElementTree as ET
import json
import logging
from datetime import datetime
from ultralytics import YOLO
from dotenv import load_dotenv
import os
from typing import Optional

# 로깅 설정
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# 환경 변수 로드
load_dotenv()

# 상수
GEMINI_MODEL = "gemini-2.0-flash"
GEMINI_API_KEY = os.getenv("GENAI_API_KEY")
ALADIN_API_KEY = os.getenv("ALADIN_API_KEY")
ALADIN_BASE_URL = "http://www.aladin.co.kr/ttb/api/ItemLookUp.aspx"
ALADIN_NAMESPACE = {"ns": "http://www.aladin.co.kr/ttb/apiguide.aspx"}
API_TIMEOUT = 10

QUALITY_PROMPT = (
    "아래 4장의 이미지는 중고 서적의 앞표지, 뒷표지, 책등, 책배 사진입니다.\n"
    "이미지를 분석하여 책의 품질 등급을 최상, 상, 중, 매입불가 중 하나로 평가하고, 그 이유를 설명해주세요.\n\n"
    "도서 품질 평가 기준:\n"
    "- 최상: 새것에 가까운 책, 변색 없음, 찢어진 흔적 없음, 닳은 흔적 없음, 낙서 없음.\n"
    "- 상: 약간의 사용감은 있으나 깨끗한 책, 희미한 변색, 작은 얼룩, 찢어진 흔적 없음, 약간의 모서리 해짐.\n"
    "- 중: 전체적인 변색, 2cm 이하의 찢어짐, 오염 있음, 낙서 있음.\n"
    "- 매입불가: 2cm 초과한 찢어짐, 심한 오염 및 낙서, 물에 젖은 흔적.\n"
)

# API 키 검증
if not GEMINI_API_KEY:
    logger.warning("GENAI_API_KEY가 설정되지 않았습니다. .env 파일을 확인하세요.")
if not ALADIN_API_KEY:
    logger.warning("ALADIN_API_KEY가 설정되지 않았습니다. .env 파일을 확인하세요.")

# Gemini API 설정
genai.configure(api_key=GEMINI_API_KEY)


def get_book_data_by_isbn(isbn: str) -> Optional[dict]:
    """알라딘 API에서 도서 정보를 가져오는 함수"""
    url = (
        f"{ALADIN_BASE_URL}?ttbkey={ALADIN_API_KEY}"
        f"&itemIdType=ISBN&ItemId={isbn}&output=xml"
        f"&Version=20131101&OptResult=usedList"
    )

    try:
        response = requests.get(url, timeout=API_TIMEOUT)
        response.raise_for_status()

        root = ET.fromstring(response.content)
        items = root.findall(".//ns:item", ALADIN_NAMESPACE)

        if not items:
            st.warning("도서 정보를 찾을 수 없습니다.")
            return None

        item = items[0]
        fields = [
            "title", "author", "pubDate", "description", "isbn", "isbn13",
            "priceSales", "priceStandard", "publisher", "cover",
            "salesPoint", "customerReviewRank",
        ]
        book_data = {}
        for field in fields:
            elem = item.find(f"ns:{field}", ALADIN_NAMESPACE)
            book_data[field] = elem.text if elem is not None and elem.text else "N/A"

        logger.info("도서 정보 조회 성공: %s", book_data.get("title", "N/A"))
        return book_data

    except requests.Timeout:
        st.error("알라딘 API 요청 시간이 초과되었습니다. 잠시 후 다시 시도해주세요.")
        logger.error("알라딘 API 타임아웃: ISBN=%s", isbn)
        return None
    except requests.RequestException as e:
        st.error("API 요청 중 오류가 발생했습니다. 잠시 후 다시 시도해주세요.")
        logger.error("알라딘 API 요청 실패: %s", e)
        return None


def generate_book_description(book_data: dict) -> str:
    """Gemini API를 사용해 책 설명을 생성하는 함수"""
    prompt = (
        f"책 제목: {book_data['title']}\n"
        f"저자: {book_data['author']}\n"
        f"출판일: {book_data['pubDate']}\n"
        f"책 설명: {book_data['description']}\n"
        f"판매 가격: {book_data['priceSales']}원\n"
        f"\n위 정보를 바탕으로 이 책에 대해 간단한 설명을 작성해 주세요."
    )

    try:
        model = genai.GenerativeModel(GEMINI_MODEL)
        response = model.generate_content(prompt)
        logger.info("책 설명 생성 완료")
        return response.text
    except Exception as e:
        logger.error("Gemini 책 설명 생성 실패: %s", e)
        return "설명 생성 중 오류가 발생했습니다. 잠시 후 다시 시도해주세요."


def save_description_to_json(book_data: dict, book_description: str) -> str:
    """도서 정보와 설명을 JSON 파일로 저장하는 함수"""
    current_time = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_name = f"book_description_{current_time}.json"

    data = {**book_data, "generated_description": book_description}
    with open(file_name, "w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=4)

    logger.info("JSON 저장 완료: %s", file_name)
    return file_name


@st.cache_resource
def load_yolo_model():
    """YOLOv8 모델 로드"""
    return YOLO("yolov8n.pt")


def yoloinf(image: Image.Image) -> Image.Image:
    """YOLOv8 객체 탐지"""
    image_np = np.array(image)
    results = load_yolo_model()(image_np)
    annotated_img = results[0].plot()
    return Image.fromarray(annotated_img[..., ::-1])


def generate_quality_evaluation(
    front_cover: Image.Image,
    back_cover: Image.Image,
    spine: Image.Image,
    page_edges: Image.Image,
) -> str:
    """Gemini Vision API를 사용하여 실제 이미지 기반 품질 평가"""
    try:
        model = genai.GenerativeModel(GEMINI_MODEL)
        response = model.generate_content(
            [QUALITY_PROMPT, front_cover, back_cover, spine, page_edges]
        )
        logger.info("품질 평가 생성 완료")
        return response.text
    except Exception as e:
        logger.error("Gemini 품질 평가 실패: %s", e)
        return "품질 평가 중 오류가 발생했습니다. 잠시 후 다시 시도해주세요."


def main():
    st.set_page_config(page_title="중고 서적 평가 시스템", page_icon="📚")
    st.title("📚 중고 서적 상태 평가 시스템")

    if not GEMINI_API_KEY or not ALADIN_API_KEY:
        st.error("API 키가 설정되지 않았습니다. .env 파일을 확인해주세요.")
        return

    col1, col2 = st.columns(2)

    with col1:
        if st.button("📚 책 정보 조회", key="book_info_button", use_container_width=True):
            st.session_state["show_isbn_input"] = True
            st.session_state["show_upload"] = False

    with col2:
        if st.button("⭐ 판매 등급 판정", key="grade_button", use_container_width=True):
            st.session_state["show_upload"] = True
            st.session_state["show_isbn_input"] = False

    # ISBN 입력 필드
    if st.session_state.get("show_isbn_input", False):
        isbn = st.text_input("ISBN을 입력하세요")
        if isbn:
            with st.spinner("도서 정보를 조회하고 있습니다..."):
                book_data = get_book_data_by_isbn(isbn)
            if book_data:
                # 도서 커버 이미지 표시
                if book_data.get("cover") and book_data["cover"] != "N/A":
                    st.image(book_data["cover"], width=200)

                with st.spinner("AI가 책 설명을 생성하고 있습니다..."):
                    book_description = generate_book_description(book_data)
                st.write("**생성된 설명:**", book_description)

                file_name = save_description_to_json(book_data, book_description)
                st.success(f"설명이 {file_name}에 저장되었습니다.")

    # 이미지 업로드 필드
    if st.session_state.get("show_upload", False):
        st.write("판매 등급 판정을 위해 4장의 이미지를 업로드하세요.")

        col_a, col_b = st.columns(2)
        with col_a:
            front_cover = st.file_uploader("앞표지", type=["jpg", "png", "jpeg"])
            spine = st.file_uploader("책등", type=["jpg", "png", "jpeg"])
        with col_b:
            back_cover = st.file_uploader("뒷표지", type=["jpg", "png", "jpeg"])
            page_edges = st.file_uploader("책배", type=["jpg", "png", "jpeg"])

        if front_cover and back_cover and spine and page_edges:
            st.success("이미지가 모두 업로드되었습니다.")

            # PIL 이미지로 변환
            img_front = Image.open(front_cover)
            img_back = Image.open(back_cover)
            img_spine = Image.open(spine)
            img_edges = Image.open(page_edges)

            # YOLO 탐지
            with st.spinner("YOLO 객체 탐지 중..."):
                detected_front = yoloinf(img_front)
                detected_back = yoloinf(img_back)
                detected_spine = yoloinf(img_spine)
                detected_edges = yoloinf(img_edges)

            col_r1, col_r2 = st.columns(2)
            with col_r1:
                st.image(detected_front, caption="앞표지 탐지 결과")
                st.image(detected_spine, caption="책등 탐지 결과")
            with col_r2:
                st.image(detected_back, caption="뒷표지 탐지 결과")
                st.image(detected_edges, caption="책배 탐지 결과")

            # Gemini Vision으로 실제 이미지 전달
            with st.spinner("Gemini AI가 품질을 평가하고 있습니다..."):
                quality_reason = generate_quality_evaluation(
                    img_front, img_back, img_spine, img_edges
                )
            st.subheader("품질 평가 결과")
            st.write(quality_reason)
        else:
            st.warning("4장의 이미지를 모두 업로드해 주세요.")


if __name__ == "__main__":
    main()
