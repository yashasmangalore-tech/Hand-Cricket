import math
import numpy as np

HAND_MODEL_PATH = "hand_landmarker.task"
NUM_CLASSES = 7

FINGER_EXTEND_RATIO = 1.20
THUMB_OUT_RATIO = 0.60

MIN_HAND_DETECTION_CONFIDENCE = 0.25
MIN_HAND_PRESENCE_CONFIDENCE = 0.25

# landmark numbers
WRIST = 0
THUMB_TIP = 4
INDEX_BASE = 5
MIDDLE_BASE = 9
FINGER_JOINTS = [(6, 8), (10, 12), (14, 16), (18, 20)]  

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]



def _dist(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def measure_hand(landmarks):
    """Work out which digits are extended and which class that gives.

    `landmarks` is the list of 21 points (each with .x and .y) for one hand.
    Distances are ratios, so the result does not depend on hand size, camera
    distance or hand rotation. The points must come from a SQUARE image so
    x and y are on the same scale (the game crops a square box).
    """

    wrist = landmarks[WRIST]
    palm_length = max(_dist(wrist, landmarks[MIDDLE_BASE]), 1e-6)

    finger_ratios = []
    for pip, tip in FINGER_JOINTS:
        pip_distance = max(_dist(landmarks[pip], wrist), 1e-6)
        finger_ratios.append(_dist(landmarks[tip], wrist) / pip_distance)
    fingers_up = [ratio > FINGER_EXTEND_RATIO for ratio in finger_ratios]

    thumb_ratio = _dist(landmarks[THUMB_TIP], landmarks[INDEX_BASE]) / palm_length
    thumb_out = thumb_ratio > THUMB_OUT_RATIO

    finger_count = sum(fingers_up)
    if thumb_out and finger_count == 0:
        gesture = 6                              
    else:
        gesture = finger_count + (1 if thumb_out else 0)   

    return {
        "class": gesture,
        "fingers_up": fingers_up,
        "finger_ratios": finger_ratios,
        "thumb_out": thumb_out,
        "thumb_ratio": thumb_ratio,
    }


def landmarks_to_class(landmarks):
    return measure_hand(landmarks)["class"]


# MediaPipe wrapper


class LandmarkRecognizer:
    """Runs the MediaPipe Hand Landmarker on a BGR image."""

    def __init__(self, model_path=HAND_MODEL_PATH):
        import os

        if not os.path.isfile(model_path):
            raise FileNotFoundError(
                f"Could not find '{model_path}'. Download hand_landmarker.task "
                "and put it in the project folder."
            )

        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self._mp = mp
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=1,
            min_hand_detection_confidence=MIN_HAND_DETECTION_CONFIDENCE,
            min_hand_presence_confidence=MIN_HAND_PRESENCE_CONFIDENCE,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)

    def detect(self, bgr_image):
        """Return the 21 landmarks of the first hand, or None if no hand."""
        import cv2

        rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(rgb),
        )
        result = self._landmarker.detect(mp_image)
        if not result.hand_landmarks:
            return None
        return result.hand_landmarks[0]

    def analyse(self, bgr_image):
        """Return (landmarks, measurement) or (None, None) when no hand."""
        landmarks = self.detect(bgr_image)
        if landmarks is None:
            return None, None
        return landmarks, measure_hand(landmarks)

    def predict_probabilities(self, bgr_image):
        """Same shape of result as the CNN path: 7 probabilities, or None.

        The values are one-hot (1.0 for the recognised class). The game
        averages them over its 0.5 s capture, so the confidence it shows is
        the share of frames that agreed on the winning class.
        """
        landmarks, measurement = self.analyse(bgr_image)
        if measurement is None:
            return None

        probabilities = np.zeros(NUM_CLASSES, dtype=np.float32)
        probabilities[measurement["class"]] = 1.0
        return probabilities

    def close(self):
        self._landmarker.close()
