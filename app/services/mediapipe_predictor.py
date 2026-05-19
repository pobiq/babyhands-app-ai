import numpy as np

from app.config import settings
from app.services.mediapipe_model_loader import MediaPipeModelLoader


class SignLanguagePredictor:
    def __init__(self, model_loader: MediaPipeModelLoader):
        self.model_loader = model_loader

    def predict(self, frame: np.ndarray, confidence_threshold: float | None = None) -> tuple[str, float]:
        threshold = (
            settings.predictor_confidence_threshold if confidence_threshold is None else confidence_threshold
        )
        landmarks = self.model_loader.extract_landmarks(frame)
        if landmarks is None:
            return "", 0.0
        if self.model_loader.is_loaded():
            prediction, confidence = self.model_loader.predict(landmarks)
            if confidence >= threshold:
                return prediction, confidence
        return "", 0.0
