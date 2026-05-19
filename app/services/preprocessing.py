"""
이미지 바이트를 디코딩하고 RGB ndarray로 정규화한다.
입력 버퍼는 함수 종료 후 즉시 GC 대상이 되며 디스크에 저장하지 않는다.
"""

import base64
import logging
import re

import cv2
import numpy as np

from app.config import settings

logger = logging.getLogger(__name__)

# data URL 접두사 제거용 (예: data:image/png;base64,...)
_DATA_URL_PREFIX = re.compile(r"^data:image/[\w+.-]+;base64,", re.IGNORECASE)


def strip_data_url_prefix(b64: str) -> str:
    """data URL 형식이면 Base64 본문만 남긴다."""

    return _DATA_URL_PREFIX.sub("", b64.strip())


def decode_base64_to_image_bytes(b64: str) -> bytes:
    """Base64 문자열을 바이너리로 디코딩한다."""

    raw = strip_data_url_prefix(b64)
    try:
        return base64.b64decode(raw, validate=True)
    except Exception as e:  # noqa: BLE001 — 사용자 입력 오류를 상위에서 400으로 변환
        logger.debug("Base64 디코딩 실패: %s", e)
        raise ValueError("유효하지 않은 Base64 이미지입니다.") from e


def bytes_to_rgb_ndarray(image_bytes: bytes) -> np.ndarray:
    """
    이미지 바이트를 OpenCV로 디코딩한 뒤 RGB uint8 배열로 반환한다.
    실패 시 ValueError를 발생시킨다.
    """

    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("이미지를 디코딩할 수 없습니다. 지원 포맷(JPEG/PNG 등)인지 확인하세요.")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb


def resize_longest_side(rgb: np.ndarray, max_side: int | None = None) -> np.ndarray:
    """
    긴 변이 max_side를 넘지 않도록 비율을 유지하며 축소한다.
    확대는 하지 않는다(MVP: 불필요한 업샘플 방지).
    """

    limit = max_side if max_side is not None else settings.max_image_side
    h, w = rgb.shape[:2]
    longest = max(h, w)
    if longest <= limit:
        return rgb
    scale = limit / float(longest)
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    return cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)


def preprocess_image_bytes(image_bytes: bytes) -> np.ndarray:
    """디코딩 + 리사이즈까지 한 번에 수행한다."""

    rgb = bytes_to_rgb_ndarray(image_bytes)
    return resize_longest_side(rgb)
