"""
MediaPipe 랜드마크로부터 지문자 후보를 고른다.
MVP 단계에서는 결정적(deterministic) 프로토타입과 코사인 유사도를 사용한 경량 분류다.
실서비스에서는 학습된 모델로 교체할 수 있다.
"""

import logging

import numpy as np

logger = logging.getLogger(__name__)

# babyhands-back letterCatalog.py 와 동일한 24글자 순서다.
HANGUL_FINGER_LETTERS: tuple[str, ...] = (
    "ㄱ",
    "ㄴ",
    "ㄷ",
    "ㄹ",
    "ㅁ",
    "ㅂ",
    "ㅅ",
    "ㅇ",
    "ㅈ",
    "ㅊ",
    "ㅋ",
    "ㅌ",
    "ㅍ",
    "ㅎ",
    "ㅏ",
    "ㅑ",
    "ㅓ",
    "ㅕ",
    "ㅗ",
    "ㅛ",
    "ㅜ",
    "ㅠ",
    "ㅡ",
    "ㅣ",
)


def landmarks_to_feature_vector(landmarks: list[dict[str, float]]) -> np.ndarray:
    """
    21개 랜드마크(dict x,y,z)를 손목 기준 정규화한 뒤 평탄화한 특징 벡터로 만든다.
    z는 손 평면 안정화를 위해 포함한다.
    """

    if len(landmarks) != 21:
        raise ValueError("랜드마크는 정확히 21개여야 합니다.")

    wrist = np.array([landmarks[0]["x"], landmarks[0]["y"], landmarks[0]["z"]], dtype=np.float64)
    pts = np.array([[p["x"], p["y"], p["z"]] for p in landmarks[1:]], dtype=np.float64)
    pts -= wrist
    norms = np.linalg.norm(pts[:, :2], axis=1)
    scale = float(np.max(norms)) + 1e-6
    pts[:, :2] /= scale
    pts[:, 2] /= scale + 1e-6
    return pts.flatten()


def _build_prototypes(dim: int, letters: tuple[str, ...]) -> np.ndarray:
    """
    글자별 결정적 단위 벡터 프로토타입 행렬 (len(letters), dim)을 생성한다.
    시드는 글자 유니코드 합으로 고정해 재현 가능하게 한다.
    """

    protos = np.zeros((len(letters), dim), dtype=np.float64)
    for i, ch in enumerate(letters):
        seed = sum(ord(c) for c in ch) + i * 9973
        rng = np.random.default_rng(seed)
        v = rng.standard_normal(dim)
        n = np.linalg.norm(v) + 1e-9
        protos[i] = v / n
    return protos


_DIM = 20 * 3  # 손목 제외 20관절 * xyz
_PROTOTYPES = _build_prototypes(_DIM, HANGUL_FINGER_LETTERS)


def classify_letter(feature: np.ndarray) -> tuple[str, float, float]:
    """
    특징 벡터에 가장 가까운 지문자와 코사인 유사도(-1~1), 0~100 스케일 accuracy를 반환한다.
    """

    if feature.shape[0] != _DIM:
        logger.warning("특징 차원 불일치: %s (기대 %s)", feature.shape[0], _DIM)
        raise ValueError("특징 벡터 차원이 올바르지 않습니다.")

    fn = feature / (np.linalg.norm(feature) + 1e-9)
    sims = _PROTOTYPES @ fn  # (n_letters,)
    best_i = int(np.argmax(sims))
    best_sim = float(sims[best_i])
    # 코사인 -1~1 → 대략적인 신뢰도 0~100
    accuracy = max(0.0, min(100.0, (best_sim + 1.0) * 50.0))
    letter = HANGUL_FINGER_LETTERS[best_i]
    return letter, best_sim, accuracy
