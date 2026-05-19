"""
환경 변수 기반 설정이다.
판정 임계값·이미지 전처리 상한을 배포 환경에서 조정할 수 있다.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """애플리케이션 전역 설정."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # 이미지 긴 변 기준 리사이즈 상한(픽셀). 메모리·추론 시간을 안정화한다.
    max_image_side: int = 640

    # 손 검출 최소 신뢰도 (MediaPipe)
    min_hand_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5

    # 코사인 유사도가 이 값 미만이면 422. 기본 -1은 MVP에서 임계값 검사를 끈다.
    classification_confidence_threshold: float = -1.0

    # 학습 모델(TFLite) 기반 인식 설정
    model_path: str = "app/model.tflite"
    model_classes_path: str = "app/korean_jamo.txt"
    predictor_confidence_threshold: float = 0.5

    # 어댑터 모델 설정 (ㅠ ㅘ ㅙ ㅝ ㅞ 전담 보정)
    # adapter_enabled=False 또는 파일이 없으면 어댑터 없이 base 모델만 동작한다.
    adapter_enabled: bool = True
    adapter_model_path: str = "app/adapter_5cls_10x55.tflite"
    adapter_labels_path: str = "app/adapter_labels.txt"

    # 로그 레벨
    log_level: str = "INFO"


settings = Settings()
