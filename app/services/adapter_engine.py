"""
어댑터 엔진: base 모델이 틀리기 쉬운 5개 모음(ㅠ ㅘ ㅙ ㅝ ㅞ)을 전담 보정한다.

피처 방식: 구 방식 (xy좌표 42 + 거리 13 = 55차원)
  adapter_5cls_10x55.tflite와 동일한 학습 피처 공간을 유지한다.
  babyhands-ai의 base 모델(vector_normalization)과는 별개 경로로 동작한다.

MediaPipe: mp.solutions.hands (Holistic은 protobuf 4.x 충돌로 사용 불가)
"""

import logging
from collections import deque
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf

logger = logging.getLogger(__name__)

# ── 자모 분류 상수 ──────────────────────────────────────────────────────────
CONSONANTS: frozenset[str] = frozenset({
    'ㄱ', 'ㄲ', 'ㄴ', 'ㄷ', 'ㄸ', 'ㄹ', 'ㅁ', 'ㅂ', 'ㅃ',
    'ㅅ', 'ㅆ', 'ㅇ', 'ㅈ', 'ㅊ', 'ㅋ', 'ㅌ', 'ㅍ', 'ㅎ',
})
ADAPTER_TARGETS: frozenset[str] = frozenset({'ㅠ', 'ㅘ', 'ㅙ', 'ㅝ', 'ㅞ'})

# ── 스위칭 조건 ─────────────────────────────────────────────────────────────
# base 대비 마진: 어댑터 신뢰도가 base 신뢰도보다 이 값 이상 높아야 교체한다
MARGIN_OVER_BASE = 0.10
# 어댑터 단독 최소 신뢰도
HARD_THRESHOLD   = 0.90
# 라벨별 세부 신뢰도 임계 (ㅙ·ㅞ는 구별이 어려워 더 높게)
LABEL_THRESH: dict[str, float] = {
    'ㅠ': 0.93, 'ㅘ': 0.95, 'ㅙ': 0.97, 'ㅝ': 0.95, 'ㅞ': 0.97,
}
# 라벨별 연속 프레임 요구치 (연속성 없으면 교체 안 함)
LABEL_CONSEC: dict[str, int] = {'ㅙ': 4, 'ㅞ': 4}
DEFAULT_THRESH  = 0.92
DEFAULT_CONSEC  = 3

# ── 피처 추출 상수 ───────────────────────────────────────────────────────────
SEQ_LEN   = 10
FEAT_DIM  = 55   # xy좌표 42 + tip-pip 거리 5 + extra 거리 8
_HAND_IDS = list(range(21))
_TIP_PIP  = [(4, 2), (8, 6), (12, 10), (16, 14), (20, 18)]
_EXTRA    = [(5, 9), (9, 13), (13, 17), (1, 5), (2, 5), (0, 5), (0, 9), (0, 17)]


def _extract_55(hands_result: Any, image_w: int, image_h: int) -> np.ndarray:
    """MediaPipe Hands 결과 → 55차원 피처 벡터 (구 방식).
    adapter_infer.py의 extract_55()와 동일한 알고리즘이다."""
    if not hands_result.multi_hand_landmarks:
        return np.zeros(FEAT_DIM, dtype=np.float32)

    lm = hands_result.multi_hand_landmarks[0]
    pts = np.array(
        [[lm.landmark[i].x * image_w, lm.landmark[i].y * image_h]
         for i in _HAND_IDS],
        dtype=np.float32,
    )

    wrist = pts[0].copy()
    pts_c = pts - wrist
    # 손목-중지 MCP 거리로 스케일 정규화
    ref = float(np.linalg.norm(pts[0] - pts[9])) or 1.0
    pts_n = pts_c / ref

    def _d(a: int, b: int) -> float:
        return float(np.linalg.norm(pts_n[a] - pts_n[b]))

    feat = np.concatenate([
        pts_n.flatten(),                                                       # 42차원
        np.array([_d(a, b) for a, b in _TIP_PIP], dtype=np.float32),          # 5차원
        np.array([_d(a, b) for a, b in _EXTRA],   dtype=np.float32),          # 8차원
    ])
    if feat.shape[0] < FEAT_DIM:
        feat = np.pad(feat, (0, FEAT_DIM - feat.shape[0]))
    return feat[:FEAT_DIM].astype(np.float32)


class AdapterEngine:
    """base 모델 결과를 보정하는 어댑터 엔진.

    adapter_5cls_10x55.tflite로 5개 어려운 모음을 전담 분류하고,
    should_switch() 조건을 만족하면 base 결과를 교체한다.

    모델 파일이 없으면 초기화 중 FileNotFoundError가 발생한다.
    호출부에서 예외를 잡아 비활성화 처리 할 것.
    """

    def __init__(
        self,
        tflite_path: str,
        labels_path: str,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        # TFLite 모델 로드 및 shape 검증
        self.interpreter = tf.lite.Interpreter(model_path=tflite_path)
        self.interpreter.allocate_tensors()
        self._in  = self.interpreter.get_input_details()[0]
        self._out = self.interpreter.get_output_details()[0]

        exp_seq = int(self._in['shape'][1])
        exp_dim = int(self._in['shape'][2])
        if exp_seq != SEQ_LEN or exp_dim != FEAT_DIM:
            raise RuntimeError(
                f"어댑터 모델 입력 shape 불일치: "
                f"예상 (1,{SEQ_LEN},{FEAT_DIM}), 실제 (1,{exp_seq},{exp_dim}). "
                f"tflite 파일 경로를 확인하세요."
            )

        # 라벨 로드
        with open(labels_path, encoding='utf-8') as f:
            self.labels: list[str] = [line.strip() for line in f if line.strip()]

        # MediaPipe Hands (Holistic 대신 사용)
        self._hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            model_complexity=1,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

        self._seq: deque[np.ndarray] = deque(maxlen=SEQ_LEN)
        _max_consec = max(list(LABEL_CONSEC.values()) + [DEFAULT_CONSEC])
        self._preds: deque[str] = deque(maxlen=_max_consec)

        logger.info(
            "AdapterEngine 초기화 완료 | tflite=%s | classes=%d (%s)",
            tflite_path,
            len(self.labels),
            ', '.join(self.labels),
        )

    def close(self) -> None:
        """MediaPipe 리소스를 해제한다."""
        self._hands.close()

    def reset(self) -> None:
        """시퀀스 버퍼와 연속 예측 버퍼를 초기화한다. 새 제스처 시작 시 호출."""
        self._seq.clear()
        self._preds.clear()

    def update(self, bgr_frame: np.ndarray) -> dict[str, Any] | None:
        """BGR 이미지 1장을 받아 시퀀스를 누적하고 추론한다.
        SEQ_LEN 프레임이 채워지지 않았으면 None을 반환한다."""
        h, w   = bgr_frame.shape[:2]
        rgb    = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        result = self._hands.process(rgb)

        feat = _extract_55(result, w, h)
        self._seq.append(feat)

        if len(self._seq) < SEQ_LEN:
            return None

        x = np.array(self._seq, dtype=np.float32)[None, ...]  # (1, 10, 55)
        self.interpreter.set_tensor(self._in['index'], x)
        self.interpreter.invoke()
        prob = self.interpreter.get_tensor(self._out['index'])[0]  # (C,)

        top_idx = int(np.argmax(prob))
        top_p   = float(prob[top_idx])
        name    = self.labels[top_idx] if top_idx < len(self.labels) else ''

        self._preds.append(name)
        logger.debug("어댑터 추론: %s (%.3f)", name, top_p)
        return {'name': name, 'conf': top_p, 'probs': prob.tolist()}

    def _is_consecutive(self, name: str, need: int) -> bool:
        """최근 need개 예측이 모두 name인지 확인한다."""
        if len(self._preds) < need:
            return False
        return all(t == name for t in list(self._preds)[-need:])

    def should_switch(
        self,
        adapter_pred: dict[str, Any] | None,
        base_name: str,
        base_conf: float | None = None,
    ) -> bool:
        """base 결과를 어댑터 결과로 교체할지 판단한다.

        교체 조건:
          1. base 결과가 자음이면 교체 금지 (ㅅ→ㅠ 오인 차단)
          2. 어댑터 결과가 ADAPTER_TARGETS(ㅠ ㅘ ㅙ ㅝ ㅞ) 에 해당해야 함
          3. 라벨별 연속 프레임 요구치 충족
          4. 라벨별 신뢰도 임계 충족
          5. (base_conf 제공 시) 어댑터 신뢰도가 base 대비 MARGIN_OVER_BASE 이상
        """
        if adapter_pred is None:
            return False

        y = adapter_pred['name']
        p = adapter_pred['conf']

        # 자음 보호: base가 자음이면 교체 안 함
        if base_name in CONSONANTS:
            return False

        # 어댑터 타깃 범위에서만 교체
        if y not in ADAPTER_TARGETS:
            return False

        need_consec = LABEL_CONSEC.get(y, DEFAULT_CONSEC)
        need_p      = max(HARD_THRESHOLD, LABEL_THRESH.get(y, DEFAULT_THRESH))

        if not self._is_consecutive(y, need_consec):
            return False
        if p < need_p:
            return False
        if base_conf is not None and p < float(base_conf) + MARGIN_OVER_BASE:
            return False

        logger.info(
            "어댑터 스위칭: %s → %s (base_conf=%.3f, adapter_conf=%.3f)",
            base_name, y, base_conf or 0.0, p,
        )
        return True
