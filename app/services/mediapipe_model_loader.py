import os
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf

from app.config import settings
from app.services.modules.utils import vector_normalization


class MediaPipeModelLoader:
    def __init__(self, model_path: str | None = None, classes_path: str | None = None):
        app_dir = Path(__file__).resolve().parents[1]      # babyhands-ai/app/
        project_dir = Path(__file__).resolve().parents[2]  # babyhands-ai/
        self.model_path = model_path or str(project_dir / "model.tflite")
        self.classes_path = classes_path or str(app_dir / "korean_jamo.txt")

        # mp.solutions.holistic은 protobuf 4.x와 충돌하므로 hands로 대체한다.
        self._hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            model_complexity=1,
            min_detection_confidence=settings.min_hand_detection_confidence,
            min_tracking_confidence=settings.min_tracking_confidence,
        )

        self.interpreter = None
        self.input_details = None
        self.output_details = None
        self.classes = self._load_classes()
        self.sequence_buffer: list[np.ndarray] = []
        self.sequence_length = 10
        self._loaded = False

        try:
            self.load_model()
        except Exception:
            self._loaded = False

    def _load_classes(self) -> list[str]:
        default_classes = [
            "ㄱ", "ㄴ", "ㄷ", "ㄹ", "ㅁ", "ㅂ", "ㅅ", "ㅇ", "ㅈ", "ㅊ",
            "ㅋ", "ㅌ", "ㅍ", "ㅎ", "ㅏ", "ㅑ", "ㅓ", "ㅕ", "ㅗ", "ㅛ",
            "ㅜ", "ㅠ", "ㅡ", "ㅣ", "ㅐ", "ㅒ", "ㅔ", "ㅖ", "ㅢ", "ㅚ", "ㅟ",
        ]
        if os.path.exists(self.classes_path):
            try:
                with open(self.classes_path, encoding="utf-8") as f:
                    classes = [line.strip() for line in f.readlines() if line.strip()]
                if classes:
                    return classes
            except Exception:
                pass
        return default_classes

    def load_model(self) -> bool:
        if self._loaded:
            return True
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"모델 파일을 찾을 수 없습니다: {self.model_path}")

        self.interpreter = tf.lite.Interpreter(model_path=self.model_path)
        self.interpreter.allocate_tensors()
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        self._loaded = True
        return True

    def is_loaded(self) -> bool:
        return self._loaded

    def extract_landmarks(self, frame: np.ndarray) -> np.ndarray | None:
        """BGR 이미지에서 오른손 랜드마크 피처 벡터를 반환한다."""
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self._hands.process(img_rgb)
        if not result.multi_hand_landmarks:
            return None

        lm = result.multi_hand_landmarks[0]
        joint = np.zeros((21, 2))
        for j, landmark in enumerate(lm.landmark):
            joint[j] = [landmark.x, landmark.y]
        vector, angle_label = vector_normalization(joint)
        return np.concatenate([vector.flatten(), angle_label.flatten()])

    def predict(self, feature: np.ndarray) -> tuple[str, float]:
        if not self._loaded or self.interpreter is None:
            return "", 0.0
        self.sequence_buffer.append(feature)
        if len(self.sequence_buffer) > self.sequence_length:
            self.sequence_buffer.pop(0)
        if len(self.sequence_buffer) < self.sequence_length:
            return "", 0.0

        input_data = np.expand_dims(
            np.array(self.sequence_buffer[-self.sequence_length:], dtype=np.float32), axis=0
        )
        self.interpreter.set_tensor(self.input_details[0]["index"], input_data)
        self.interpreter.invoke()
        output_data = self.interpreter.get_tensor(self.output_details[0]["index"])
        predictions = output_data[0]
        class_id = int(np.argmax(predictions))
        confidence = float(predictions[class_id])
        if class_id < len(self.classes):
            return self.classes[class_id], confidence
        return "", 0.0

    def reset_sequence(self):
        self.sequence_buffer = []
