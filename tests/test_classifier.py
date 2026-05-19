"""
지문자 분류·특징 추출 단위 테스트다.
"""

import numpy as np
import pytest

from app.services.classifier import (
    HANGUL_FINGER_LETTERS,
    classify_letter,
    landmarks_to_feature_vector,
)


def _dummy_landmarks() -> list[dict[str, float]]:
    """평면 위에 펼친 손 모양에 가까운 더미 21점."""

    pts = []
    for i in range(21):
        pts.append({"x": 0.3 + i * 0.01, "y": 0.4 + (i % 3) * 0.02, "z": i * 0.001})
    return pts


def test_landmarks_to_feature_vector_shape() -> None:
    """특징 벡터 차원은 (20*3,) 이다."""

    feat = landmarks_to_feature_vector(_dummy_landmarks())
    assert feat.shape == (60,)


def test_landmarks_to_feature_vector_rejects_wrong_count() -> None:
    """21개가 아니면 ValueError."""

    with pytest.raises(ValueError):
        landmarks_to_feature_vector([{"x": 0, "y": 0, "z": 0}])


def test_classify_letter_returns_catalog_letter() -> None:
    """분류 결과는 24글자 목록에 포함된다."""

    feat = landmarks_to_feature_vector(_dummy_landmarks())
    letter, sim, acc = classify_letter(feat)
    assert letter in HANGUL_FINGER_LETTERS
    assert -1.0 <= sim <= 1.0
    assert 0.0 <= acc <= 100.0


def test_classify_deterministic() -> None:
    """동일 랜드마크는 항상 같은 글자로 매핑된다."""

    lm = _dummy_landmarks()
    f1 = landmarks_to_feature_vector(lm)
    f2 = landmarks_to_feature_vector(lm)
    a1, _, _ = classify_letter(f1)
    a2, _, _ = classify_letter(f2)
    assert a1 == a2
    assert np.allclose(f1, f2)
