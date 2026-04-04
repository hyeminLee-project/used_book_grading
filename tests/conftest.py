import os

import pytest


@pytest.fixture(autouse=True)
def _set_test_env(monkeypatch):
    """테스트 환경에서 실제 API 호출을 방지한다."""
    monkeypatch.setenv("GENAI_API_KEY", "test-key")
    monkeypatch.setenv("ALADIN_API_KEY", "test-key")
