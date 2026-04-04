# Used Book Grading — Project Guide

## Overview

중고 서적의 품질 등급을 YOLOv8 + Gemini Vision으로 자동 판정하는 Streamlit 앱.

## Tech Stack

- **Runtime**: Python 3.10+
- **Framework**: Streamlit
- **AI**: Google Gemini 2.0 Flash (Vision), YOLOv8
- **API**: 알라딘 Open API

## Project Structure

```text
app.py                  # Entry point (thin — import + routing only)
src/
├── types.py            # Shared types (BookData, DetectionResult, BookImages, QualityGrade)
├── config/
│   ├── settings.py     # Env vars, constants, logging
│   └── prompts.py      # AI prompt templates
├── services/
│   ├── aladin.py       # Aladin API (book lookup, JSON export)
│   └── gemini.py       # Gemini API (description, quality evaluation)
├── models/
│   └── detector.py     # YOLOv8 detection pipeline
└── ui/
    ├── book_info.py    # ISBN lookup screen
    └── grading.py      # Quality grading screen
tests/                  # pytest (mirrors src/ structure)
notebooks/              # Experiment notebooks (Faster R-CNN, etc.)
```

## Conventions

### Architecture

- `app.py`는 thin entry point — 비즈니스 로직을 넣지 않는다
- 공유 타입은 `src/types.py`에 정의 — 모듈 간 `dict` 전달 대신 dataclass 사용
- UI(`src/ui/`)는 서비스(`src/services/`)를 호출, 서비스는 UI를 import하지 않는다
- 설정/상수는 `src/config/settings.py`, 프롬프트는 `src/config/prompts.py`

### Code

- Python 3.10+ (type hints, `match`, `|` union 사용 가능)
- 사용자 대면 에러 메시지는 한국어
- 불필요한 주석 금지 — 로직이 자명하지 않을 때만
- 사용하지 않는 코드는 삭제

### Testing

- `pytest` 사용
- 테스트 파일: `tests/test_<module>.py`
- 외부 API는 mock/patch — 실제 호출 금지
- `conftest.py`에서 테스트 환경변수 자동 설정

### Commands

```bash
# 앱 실행
streamlit run app.py

# 테스트
pytest tests/ -v

# 의존성 설치
pip install -r requirements.txt
```

### Environment Variables

`.env` 파일에 두 개의 API 키 필요:

- `GENAI_API_KEY` — Google Gemini API
- `ALADIN_API_KEY` — 알라딘 Open API

### Security

- `.env` 파일 절대 커밋하지 않음
- API 키는 환경변수(`src/config/settings.py`)로만 관리
- AI 응답은 UI에서 그대로 표시하되, 시스템 프롬프트에 출력 형식을 강제
