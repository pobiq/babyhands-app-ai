"""
이미지 바이트 → 전처리 → 손 랜드마크 → 지문자 분류까지 오케스트레이션한다.

파이프라인:
  1. 이미지 전처리 (Base64 디코딩 / 리사이즈)
  2. HandLandmarkExtractor: base 모델용 랜드마크 추출 (vector_normalization 피처)
  3. SignLanguagePredictor: TFLite base 모델 추론 → letter, confidence
  4. AdapterEngine (옵션): 구 방식(xy+거리 55차원) 병렬 추론 → 어려운 모음 보정
  5. should_switch() 조건 충족 시 base 결과를 어댑터 결과로 교체
"""

import logging
import time
from typing import Any

import cv2

from app.services.adapter_engine import AdapterEngine
from app.services.hand_landmarks import HandLandmarkExtractor
from app.services.mediapipe_model_loader import MediaPipeModelLoader
from app.services.mediapipe_predictor import SignLanguagePredictor
from app.services.preprocessing import preprocess_image_bytes

logger = logging.getLogger(__name__)
_model_loader = MediaPipeModelLoader()
_predictor    = SignLanguagePredictor(_model_loader)


def run_recognition(
    image_bytes: bytes,
    extractor: HandLandmarkExtractor,
    adapter: AdapterEngine | None = None,
) -> dict[str, Any]:
    """
    인식 파이프라인을 동기로 실행한다.
    성공 시 letter, accuracy, landmarks, inference_ms 포함 dict.
    실패 시 error 키에 사유 문자열.
    """

    t0 = time.perf_counter()
    try:
        rgb = preprocess_image_bytes(image_bytes)
    except ValueError as e:
        return {"error": "INVALID_IMAGE", "message": str(e)}

    # ── base 모델 추론 ─────────────────────────────────────────────────────
    landmarks   = extractor.extract(rgb)
    bgr         = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    letter, confidence = _predictor.predict(bgr)

    # ── 어댑터 추론 (옵션) ─────────────────────────────────────────────────
    if adapter is not None:
        adapter_pred = adapter.update(bgr)
        if adapter.should_switch(adapter_pred, letter, confidence):
            # base 결과를 어댑터 결과로 교체
            letter     = adapter_pred['name']    # type: ignore[index]
            confidence = adapter_pred['conf']    # type: ignore[index]

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    if landmarks is None:
        logger.info("손 미감지 inference_ms=%.2f", elapsed_ms)
        print(f"[인식 결과] 손 미감지 | 처리시간: {elapsed_ms:.2f}ms")
        return {"error": "NO_HAND", "message": "손을 감지하지 못했습니다.", "inference_ms": elapsed_ms}

    if not letter:
        logger.info("저신뢰 inference_ms=%.2f confidence=%.4f", elapsed_ms, confidence)
        print(f"[인식 결과] 신뢰도 낮음 | 정확도: {confidence * 100:.2f}% | 처리시간: {elapsed_ms:.2f}ms")
        return {"error": "LOW_CONFIDENCE", "message": "인식 신뢰도가 낮습니다.", "inference_ms": elapsed_ms}

    accuracy = confidence * 100.0

    logger.info(
        "인식 완료 letter=%s accuracy=%.2f confidence=%.4f inference_ms=%.2f",
        letter, accuracy, confidence, elapsed_ms,
    )
    print(f"[인식 결과] 손동작: {letter} | 정확도: {accuracy:.2f}% | 처리시간: {elapsed_ms:.2f}ms")

    return {
        "letter":      letter,
        "accuracy":    round(accuracy, 2),
        "landmarks":   landmarks,
        "inference_ms": elapsed_ms,
        "confidence":  confidence,
    }
