"""
FastAPI 엔드포인트 통합 테스트다.
"""

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from app.main import app

# 유효한 최소 PNG (전처리까지 통과하는 Base64)
_MIN_PNG_B64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="


@pytest.fixture
def client() -> TestClient:
    """lifespan 이 포함된 TestClient."""

    with TestClient(app) as c:
        yield c


def test_health(client: TestClient) -> None:
    """헬스체크는 success 포맷을 따른다."""

    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["success"] is True
    assert body["data"]["status"] == "ok"


def test_recognize_json_missing_image(client: TestClient) -> None:
    """JSON 에 이미지 필드가 없으면 400."""

    res = client.post("/recognize", json={})
    assert res.status_code == 400


def test_recognize_json_invalid_base64(client: TestClient) -> None:
    """잘못된 Base64는 400."""

    res = client.post("/recognize", json={"image_base64": "not-valid-base64!!!"})
    assert res.status_code == 400


@patch("app.main.run_recognition")
def test_recognize_success_mock(mock_run, client: TestClient) -> None:
    """인식 파이프라인을 목으로 성공 응답을 검증한다."""

    mock_run.return_value = {
        "letter": "ㄱ",
        "accuracy": 77.5,
        "landmarks": [{"x": 0.1, "y": 0.2, "z": 0.0}] * 21,
        "inference_ms": 12.3,
        "confidence": 0.5,
    }
    res = client.post("/recognize", json={"image_base64": _MIN_PNG_B64})
    assert res.status_code == 200
    body = res.json()
    assert body["success"] is True
    assert body["data"]["letter"] == "ㄱ"
    assert body["data"]["accuracy"] == 77.5
    assert len(body["data"]["landmarks"]) == 21


@patch("app.main.run_recognition")
def test_recognize_no_hand_mock(mock_run, client: TestClient) -> None:
    """손 미감지 시 422."""

    mock_run.return_value = {"error": "NO_HAND", "message": "손을 감지하지 못했습니다.", "inference_ms": 1.0}
    res = client.post("/api/recognize", json={"frame": _MIN_PNG_B64})
    assert res.status_code == 422
