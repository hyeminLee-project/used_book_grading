# 📚 중고 서적 상태 자동 평가 시스템

YOLOv8과 Gemini Vision API를 활용하여 중고 서적의 품질 등급을 자동으로 판정하는 Streamlit 웹 앱입니다.

## 주요 기능

| 기능 | 설명 |
|------|------|
| **도서 정보 조회** | ISBN 입력 → 알라딘 API로 도서 정보 조회 + Gemini AI 설명 생성 |
| **판매 등급 판정** | 4장의 이미지(앞표지, 뒷표지, 책등, 책배) → YOLOv8 탐지 + Gemini Vision 품질 평가 |

### 품질 등급 기준

- **최상**: 새것에 가까운 책, 변색/찢어짐/낙서 없음
- **상**: 약간의 사용감, 희미한 변색, 작은 얼룩
- **중**: 전체적 변색, 2cm 이하 찢어짐, 오염/낙서 있음
- **매입불가**: 심한 찢어짐/오염/낙서, 물에 젖은 흔적

## 기술 스택

| 분류 | 기술 |
|------|------|
| Frontend | Streamlit |
| AI/ML | Google Gemini 2.0 Flash, YOLOv8 |
| API | 알라딘 Open API |
| Language | Python 3.10+ |
| Testing | pytest |

## 설치 및 실행

```bash
# 1. 클론
git clone https://github.com/hyeminLee-project/used_book_grading.git
cd used_book_grading

# 2. 가상환경 생성 및 활성화
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 3. 의존성 설치
pip install -r requirements.txt

# 4. 환경변수 설정
cp .env.example .env
# .env 파일에 API 키 입력

# 5. 실행
streamlit run app.py
```

## 프로젝트 구조

```text
used_book_grading/
├── app.py                      # 진입점 (thin entry point)
├── src/
│   ├── types.py                # 공유 타입 (BookData, DetectionResult, BookImages)
│   ├── config/
│   │   ├── settings.py         # 환경변수, 상수, 로깅 설정
│   │   └── prompts.py          # AI 프롬프트 템플릿
│   ├── services/
│   │   ├── aladin.py           # 알라딘 API 도서 조회
│   │   └── gemini.py           # Gemini AI 설명/품질 평가
│   ├── models/
│   │   └── detector.py         # YOLOv8 객체 탐지 파이프라인
│   └── ui/
│       ├── book_info.py        # 도서 정보 조회 화면
│       └── grading.py          # 판매 등급 판정 화면
├── tests/                      # pytest 테스트
│   ├── conftest.py             # 테스트 fixture
│   ├── test_types.py
│   └── test_aladin.py
├── notebooks/                  # 실험 노트북
│   └── faster_RCNN_20241020_code.ipynb
├── requirements.txt
├── .env.example
├── CLAUDE.md                   # 프로젝트 가이드 (for Claude Code)
└── README.md
```

## API 참고

- [알라딘 Open API 가이드](https://docs.google.com/document/d/1mX-WxuoGs8Hy-QalhHcvuV17n50uGI2Sg_GHofgiePE/edit)
- [Google Gemini API 문서](https://ai.google.dev/gemini-api/docs?hl=ko)

## 라이선스

MIT License
