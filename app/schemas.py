"""
API 요청·응답 스키마다.
"""

from typing import Any

from pydantic import BaseModel, Field


class LandmarkPoint(BaseModel):
    """단일 손 관절 좌표(이미지 대비 정규화 0~1)."""

    x: float
    y: float
    z: float


class RecognizeData(BaseModel):
    """인식 성공 시 data 필드."""

    letter: str = Field(..., description="판정된 지문자 한 글자")
    accuracy: float = Field(..., ge=0, le=100, description="판정 신뢰도 0~100")
    landmarks: list[LandmarkPoint] = Field(..., description="손 랜드마크 21개")


class SuccessResponse(BaseModel):
    """표준 성공 응답."""

    success: bool = True
    data: RecognizeData


class ErrorResponse(BaseModel):
    """표준 실패 응답(HTTP 4xx와 함께 사용)."""

    success: bool = False
    error: str


class RecognizeJsonBody(BaseModel):
    """JSON 본문으로 이미지를 받을 때."""

    image_base64: str | None = Field(None, description="Base64 인코딩 이미지 (data URL 접두사 허용)")
    frame: str | None = Field(None, description="image_base64와 동일 목적의 별칭")
    image: str | None = Field(None, description="image_base64 별칭")


def success_json(data: dict[str, Any]) -> dict[str, Any]:
    """레거시/백엔드 연동용 래퍼 dict를 만든다."""

    return {"success": True, "data": data}
