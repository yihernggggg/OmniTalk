"""
Word-level ASL Classifier (1st Place Kaggle GISLR Solution)

Uses the 1st-place TFLite model from the Google Isolated Sign Language
Recognition competition (by hoyso48, MIT license).

The model takes raw holistic landmarks (num_frames, 543, 3) and handles
all preprocessing internally (landmark selection, normalization, velocity).
Output: 250 class logits.
"""

import json
import logging
import os
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

TFLITE_MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.tflite")
LABEL_MAP_PATH = os.path.join(os.path.dirname(__file__), "sign_to_prediction_index_map.json")


# ──────────────────────────────────────────────────────────────────────
# Frame Buffer (per-client sliding window)
# ──────────────────────────────────────────────────────────────────────

class FrameBuffer:
    """Per-client buffer collecting holistic landmark frames."""

    def __init__(self, max_frames: int = 64):
        self.max_frames = max_frames
        self.frames: List[np.ndarray] = []  # Each frame is (543, 3)
        self.last_prediction: Optional[str] = None
        self.prediction_count: int = 0
        self.cooldown_frames: int = 0

    def add_frame(self, frame: np.ndarray) -> None:
        """Add a (543, 3) landmark frame."""
        self.frames.append(frame)
        if len(self.frames) > self.max_frames:
            self.frames.pop(0)
        if self.cooldown_frames > 0:
            self.cooldown_frames -= 1

    def is_ready(self, min_frames: int = 10) -> bool:
        return len(self.frames) >= min_frames and self.cooldown_frames == 0

    def get_sequence(self) -> np.ndarray:
        """Return (T, 543, 3) array."""
        return np.array(self.frames, dtype=np.float32)

    def set_cooldown(self, frames: int = 10) -> None:
        self.cooldown_frames = frames

    def has_motion(self, threshold: float = 0.005) -> bool:
        """Check for hand motion using the hand landmark slots."""
        if len(self.frames) < 5:
            return False
        recent = np.array(self.frames[-5:])  # (5, 543, 3)
        # Check hand landmarks (468-488 for left, 522-542 for right)
        hands = np.concatenate([recent[:, 468:489, :], recent[:, 522:543, :]], axis=1)
        valid = ~np.isnan(hands)
        if not np.any(valid):
            return False
        hands_clean = np.where(valid, hands, 0.0)
        variance = np.mean(np.var(hands_clean, axis=0))
        return variance > threshold


# ──────────────────────────────────────────────────────────────────────
# Word Classifier (TFLite inference)
# ──────────────────────────────────────────────────────────────────────

class WordClassifier:
    """Wraps the 1st-place TFLite model for word-level ASL recognition.

    The TFLite model accepts (num_frames, 543, 3) raw holistic landmarks
    and outputs (250,) logits. All preprocessing is baked into the model.
    """

    def __init__(self, model_path: str = TFLITE_MODEL_PATH):
        self.model_path = model_path
        self.interpreter = None
        self.labels: List[str] = []
        self.buffers: Dict[str, FrameBuffer] = defaultdict(FrameBuffer)

    def load(self) -> None:
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(
                f"TFLite model not found at {self.model_path}. "
                "Download from https://huggingface.co/sign/kaggle-asl-signs-1st-place"
            )
        if not os.path.exists(LABEL_MAP_PATH):
            raise FileNotFoundError(
                f"Label map not found at {LABEL_MAP_PATH}. "
                "Download sign_to_prediction_index_map.json from HuggingFace."
            )

        # Load TFLite model
        try:
            import tensorflow as tf
            self.interpreter = tf.lite.Interpreter(model_path=self.model_path)
        except ImportError:
            from tflite_runtime.interpreter import Interpreter
            self.interpreter = Interpreter(model_path=self.model_path)

        self.interpreter.allocate_tensors()
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()

        logger.info("TFLite input shape: %s", self.input_details[0]["shape"])
        logger.info("TFLite output shape: %s", self.output_details[0]["shape"])

        # Load label map (sign_name -> index)
        with open(LABEL_MAP_PATH, "r") as f:
            sign_map = json.load(f)
        self.labels = [""] * len(sign_map)
        for sign, idx in sign_map.items():
            self.labels[idx] = sign

        logger.info("Word classifier loaded: %d classes (1st place GISLR)", len(self.labels))

    def assemble_holistic_frame(
        self,
        face_landmarks=None,
        left_hand_landmarks=None,
        right_hand_landmarks=None,
        pose_landmarks=None,
    ) -> np.ndarray:
        """Assemble landmarks from separate detectors into a (543, 3) array.

        Holistic layout:
          0-467:   face mesh (468)
          468-488: left hand (21)
          489-521: pose (33)
          522-542: right hand (21)
        """
        frame = np.full((543, 3), np.nan, dtype=np.float32)

        if face_landmarks:
            for i, lm in enumerate(face_landmarks[:468]):
                frame[i] = [lm.x, lm.y, lm.z]

        if left_hand_landmarks:
            for i, lm in enumerate(left_hand_landmarks[:21]):
                frame[468 + i] = [lm.x, lm.y, lm.z]

        if pose_landmarks:
            for i, lm in enumerate(pose_landmarks[:33]):
                frame[489 + i] = [lm.x, lm.y, lm.z]

        if right_hand_landmarks:
            for i, lm in enumerate(right_hand_landmarks[:21]):
                frame[522 + i] = [lm.x, lm.y, lm.z]

        return frame

    def process_frame(
        self,
        face_landmarks=None,
        left_hand_landmarks=None,
        right_hand_landmarks=None,
        pose_landmarks=None,
        client_id: str = "default",
    ) -> Optional[Tuple[str, float]]:
        """Add a frame and attempt classification.

        Returns (word, confidence) if a word is detected, None otherwise.
        """
        if self.interpreter is None:
            self.load()

        # Assemble into holistic format (543, 3)
        frame = self.assemble_holistic_frame(
            face_landmarks, left_hand_landmarks, right_hand_landmarks, pose_landmarks
        )

        buf = self.buffers[client_id]
        buf.add_frame(frame)

        if not buf.is_ready(min_frames=10):
            return None

        if not buf.has_motion():
            logger.debug("No hand motion, skipping")
            return None

        # Get sequence and run inference
        seq = buf.get_sequence()  # (T, 543, 3)

        self.interpreter.resize_tensor_input(
            self.input_details[0]["index"], seq.shape
        )
        self.interpreter.allocate_tensors()
        self.interpreter.set_tensor(self.input_details[0]["index"], seq)
        self.interpreter.invoke()

        output = self.interpreter.get_tensor(self.output_details[0]["index"])  # (250,)
        probs = _softmax(output)
        best_idx = int(np.argmax(probs))
        confidence = float(probs[best_idx])

        word = self.labels[best_idx]
        logger.info("Prediction: '%s' (confidence: %.3f)", word, confidence)

        if confidence < 0.5:
            return None

        # Require consecutive agreement to reduce false positives
        if word == buf.last_prediction:
            buf.prediction_count += 1
        else:
            buf.last_prediction = word
            buf.prediction_count = 1

        if buf.prediction_count >= 2:
            buf.set_cooldown(6)
            buf.prediction_count = 0
            buf.last_prediction = None
            return (word, confidence)

        return None

    def reset_client(self, client_id: str) -> None:
        self.buffers.pop(client_id, None)


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / e.sum()
