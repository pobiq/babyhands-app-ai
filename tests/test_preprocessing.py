"""
이미지 전처리 단위 테스트다.
"""

import numpy as np
import pytest

from app.services.preprocessing import (
    decode_base64_to_image_bytes,
    preprocess_image_bytes,
    strip_data_url_prefix,
)


def test_strip_data_url_prefix() -> None:
    """data URL 접두사를 제거한다."""

    raw = "R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7"
    wrapped = f"data:image/png;base64,{raw}"
    assert strip_data_url_prefix(wrapped) == raw


def test_decode_base64_invalid() -> None:
    """잘못된 Base64는 ValueError."""

    with pytest.raises(ValueError):
        decode_base64_to_image_bytes("@@@not-base64@@@")


def test_preprocess_tiny_png() -> None:
    """1x1 PNG 바이트는 RGB 배열로 디코딩된다."""

    # 최소 유효 PNG (1x1 투명)
    b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
    blob = decode_base64_to_image_bytes(b64)
    rgb = preprocess_image_bytes(blob)
    assert rgb.ndim == 3
    assert rgb.shape[2] == 3
    assert rgb.dtype == np.uint8
