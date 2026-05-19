"""
Babyhands AI Core — FastAPI 진입점이다.
"""

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from app.config import settings
from app.schemas import RecognizeJsonBody, success_json
from app.services.adapter_engine import AdapterEngine
from app.services.hand_landmarks import HandLandmarkExtractor
from app.services.recognition import run_recognition

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger(__name__)

_extractor: HandLandmarkExtractor | None = None
_adapter: AdapterEngine | None = None


def get_extractor() -> HandLandmarkExtractor:
    """요청 단위로 공유하는 MediaPipe 추출기를 반환한다."""

    global _extractor  # noqa: PLW0603
    if _extractor is None:
        raise RuntimeError("HandLandmarkExtractor 가 초기화되지 않았습니다.")
    return _extractor


def get_adapter() -> AdapterEngine | None:
    """어댑터 엔진을 반환한다. 비활성화 시 None."""

    return _adapter


@asynccontextmanager
async def lifespan(app: FastAPI):
    """앱 기동 시 MediaPipe 및 어댑터 리소스를 초기화한다."""

    global _extractor, _adapter  # noqa: PLW0603

    logger.info("MediaPipe Hands 초기화 중…")
    _extractor = HandLandmarkExtractor()

    # 어댑터 초기화: 모델 파일이 없거나 비활성화 시 경고만 남기고 계속 진행한다
    if settings.adapter_enabled:
        try:
            _adapter = AdapterEngine(
                tflite_path=settings.adapter_model_path,
                labels_path=settings.adapter_labels_path,
                min_detection_confidence=settings.min_hand_detection_confidence,
                min_tracking_confidence=settings.min_tracking_confidence,
            )
        except Exception as exc:
            logger.warning("AdapterEngine 초기화 실패 → 어댑터 없이 실행: %s", exc)
            _adapter = None
    else:
        logger.info("어댑터 비활성화 (ADAPTER_ENABLED=false)")

    try:
        yield
    finally:
        if _extractor is not None:
            _extractor.close()
            _extractor = None
        if _adapter is not None:
            _adapter.close()
            _adapter = None
        logger.info("MediaPipe 리소스 해제 완료")


app = FastAPI(
    title="Babyhands AI Core",
    description="수어 지문자 인식 (MediaPipe Hands + 경량 분류)",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict:
    """로드밸런서·백엔드 헬스체크용."""

    return {"success": True, "data": {"status": "ok"}}


async def _read_image_from_request(request: Request) -> bytes:
    """multipart 또는 JSON(Base64)에서 이미지 바이트를 꺼낸다."""

    ct = request.headers.get("content-type", "").lower()
    if "multipart/form-data" in ct:
        form = await request.form()
        upload = form.get("file")
        if upload is None:
            upload = form.get("image")
        if upload is None:
            raise HTTPException(status_code=400, detail="multipart 에서 file 또는 image 필드가 필요합니다.")
        if not hasattr(upload, "read"):
            raise HTTPException(status_code=400, detail="올바른 파일 필드가 아닙니다.")
        data = await upload.read()
        if not data:
            raise HTTPException(status_code=400, detail="빈 파일입니다.")
        return data

    if "application/json" in ct:
        try:
            body = await request.json()
        except json.JSONDecodeError as e:
            raise HTTPException(status_code=400, detail="JSON 본문이 올바르지 않습니다.") from e
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="JSON 객체가 필요합니다.")
        parsed = RecognizeJsonBody.model_validate(body)
        b64 = parsed.image_base64 or parsed.frame or parsed.image
        if not b64:
            raise HTTPException(
                status_code=400,
                detail="image_base64, frame, image 중 하나에 Base64 이미지가 필요합니다.",
            )
        from app.services.preprocessing import decode_base64_to_image_bytes

        try:
            return decode_base64_to_image_bytes(b64)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e

    raise HTTPException(
        status_code=400,
        detail="Content-Type 은 application/json 또는 multipart/form-data 여야 합니다.",
    )


async def _recognize_handler(request: Request, extractor: HandLandmarkExtractor) -> JSONResponse:
    """인식 공통 처리: 이미지 읽기 → 스레드에서 MediaPipe + 어댑터 실행."""

    image_bytes = await _read_image_from_request(request)
    adapter = get_adapter()

    def _run() -> dict:
        return run_recognition(image_bytes, extractor, adapter)

    result = await asyncio.to_thread(_run)

    if result.get("error") == "INVALID_IMAGE":
        logger.warning("recognize failed: INVALID_IMAGE")
        raise HTTPException(status_code=400, detail=result.get("message", "이미지 처리 실패"))

    # 손 미감지·저신뢰 → 400 에러 대신 accuracy 0 으로 정상 응답해 Flutter 재시도를 부드럽게 처리한다.
    if result.get("error") in ("NO_HAND", "LOW_CONFIDENCE"):
        logger.info("recognize result: %s", result.get("error"))
        payload = {
            "letter": "",
            "accuracy": 0,
            "landmarks": [],
            "inference_ms": round(result.get("inference_ms", 0), 2),
        }
        return JSONResponse(content=success_json(payload))

    logger.info(
        "recognize result: letter=%s accuracy=%s inference_ms=%s",
        result.get("letter"),
        result.get("accuracy"),
        round(result.get("inference_ms", 0), 2),
    )

    payload = {
        "letter": result["letter"],
        "accuracy": result["accuracy"],
        "landmarks": result["landmarks"],
        "inference_ms": round(result.get("inference_ms", 0), 2),
    }
    return JSONResponse(content=success_json(payload))


@app.post("/recognize")
async def recognize_root(
    request: Request,
    extractor: Annotated[HandLandmarkExtractor, Depends(get_extractor)],
) -> JSONResponse:
    """Node 백엔드 기본 경로: POST {AI_CORE_BASE_URL}/recognize"""

    return await _recognize_handler(request, extractor)


@app.post("/api/recognize")
async def recognize_api(
    request: Request,
    extractor: Annotated[HandLandmarkExtractor, Depends(get_extractor)],
) -> JSONResponse:
    """문서화용 별칭: POST /api/recognize"""

    return await _recognize_handler(request, extractor)
