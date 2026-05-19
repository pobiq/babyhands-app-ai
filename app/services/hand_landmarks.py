"""
MediaPipe Hands로 정지 이미지에서 손 랜드마크를 추출한다.
"""

import logging

import mediapipe as mp
import numpy as np

from app.config import settings

logger = logging.getLogger(__name__)


class HandLandmarkExtractor:
    """이미지 한 장에서 최대 한 손의 랜드마크를 추출한다."""

    def __init__(self) -> None:
        self._hands = mp.solutions.hands.Hands(
            static_image_mode=True,
            max_num_hands=1,
            model_complexity=1,
            min_detection_confidence=settings.min_hand_detection_confidence,
            min_tracking_confidence=settings.min_tracking_confidence,
        )

    def close(self) -> None:
        """내부 리소스를 해제한다."""

        self._hands.close()

    def extract(self, rgb_image: np.ndarray) -> list[dict[str, float]] | None:
        """
        RGB uint8 이미지에서 손이 보이면 21개 랜드마크 dict 리스트를 반환하고,
        없으면 None이다.
        """

        if rgb_image.ndim != 3 or rgb_image.shape[2] != 3:
            raise ValueError("rgb_image는 HxWx3 RGB 배열이어야 합니다.")

        result = self._hands.process(rgb_image)
        if not result.multi_hand_landmarks:
            return None

        lm = result.multi_hand_landmarks[0]
        return [{"x": float(p.x), "y": float(p.y), "z": float(p.z)} for p in lm.landmark]
