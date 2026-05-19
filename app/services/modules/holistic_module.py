import cv2
import mediapipe as mp


class HolisticDetector:
    def __init__(
        self,
        static_image_mode: bool = False,
        model_complexity: int = 1,
        smooth_landmarks: bool = True,
        enable_segmentation: bool = False,
        smooth_segmentation: bool = True,
        refine_face_landmarks: bool = False,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ):
        self.mp_holistic = mp.solutions.holistic
        self.holistics = self.mp_holistic.Holistic(
            static_image_mode,
            model_complexity,
            smooth_landmarks,
            enable_segmentation,
            smooth_segmentation,
            refine_face_landmarks,
            min_detection_confidence,
            min_tracking_confidence,
        )
        self.results = None

    def find_holistic(self, img, draw: bool = False):
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.results = self.holistics.process(img_rgb)
        return img

    def find_right_hand_landmark(self, img):
        if self.results is None or not self.results.right_hand_landmarks:
            return [], None

        right_hand_lm_list = []
        for idx, lm in enumerate(self.results.right_hand_landmarks.landmark):
            h, w, _ = img.shape
            cx, cy, cz = int(lm.x * w), int(lm.y * h), lm.z
            right_hand_lm_list.append([idx, cx, cy, cz])
        return right_hand_lm_list, self.results.right_hand_landmarks
