"""
Sign Language Processor
Uses MediaPipe Hands (Tasks API) for landmark detection and a trained
1DCNN+Transformer word classifier to translate hand signs into ASL words.
"""

import base64
import logging
import os
import time
from typing import List, Optional

import cv2
import numpy as np
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions
from mediapipe.tasks.python.vision.core.image import Image as MpImage

from models import HandLandmark, ProcessedSignResult, SignLanguage
from word_classifier import WordClassifier

MODEL_PATH = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")
WORD_MODEL_PATH = os.path.join(os.path.dirname(__file__), "asl_word_model.pt")

logger = logging.getLogger(__name__)


class SignLanguageProcessor:
    """Processes camera frames to detect hand landmarks and classify ASL words."""

    def __init__(self):
        self.detector: Optional[HandLandmarker] = None
        self.word_classifier: Optional[WordClassifier] = None
        self._initialized = False

    def initialize(self) -> None:
        """Initialize the MediaPipe HandLandmarker and word classifier."""
        if self._initialized:
            return

        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Hand landmarker model not found at {MODEL_PATH}. "
                "Download it from https://storage.googleapis.com/mediapipe-models/"
                "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
            )

        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=MODEL_PATH),
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.detector = HandLandmarker.create_from_options(options)

        # Load word-level classifier if available
        if os.path.exists(WORD_MODEL_PATH):
            self.word_classifier = WordClassifier(WORD_MODEL_PATH)
            self.word_classifier.load()
            logger.info("Word-level ASL classifier loaded")
        else:
            self.word_classifier = None
            logger.info("Word-level model not found at %s", WORD_MODEL_PATH)

        self._initialized = True
        logger.info("SignLanguageProcessor initialized with MediaPipe Tasks API")

    def cleanup(self) -> None:
        """Release MediaPipe resources."""
        if self.detector:
            self.detector.close()
            self.detector = None
        self._initialized = False
        logger.info("SignLanguageProcessor cleaned up")

    async def process_image(
        self,
        image_data: str,
        language: SignLanguage = SignLanguage.ASL,
        client_id: str = "unknown",
    ) -> ProcessedSignResult:
        """Process a base64-encoded image and return gesture detection results."""
        if not self._initialized or not self.detector:
            self.initialize()

        start_time = time.time()

        # Decode base64 image
        try:
            if "," in image_data:
                image_data = image_data.split(",", 1)[1]

            img_bytes = base64.b64decode(image_data)
            np_arr = np.frombuffer(img_bytes, np.uint8)
            frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

            if frame is None:
                raise ValueError("Failed to decode image")
        except Exception as e:
            logger.error("Image decode error: %s", e)
            return self._empty_result(start_time)

        # Convert BGR → RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Wrap in MediaPipe Image and run detection
        mp_image = MpImage(image_format=1, data=rgb_frame)  # 1 = SRGB
        results = self.detector.detect(mp_image)

        if not results.hand_landmarks:
            logger.debug("No hands detected in frame")
            return self._empty_result(start_time)

        # Convert MediaPipe landmarks to our model
        all_hand_landmarks: List[List[HandLandmark]] = []
        handedness_list: List[str] = []

        for idx, hand_lms in enumerate(results.hand_landmarks):
            lm_list = [
                HandLandmark(
                    x=lm.x,
                    y=lm.y,
                    z=lm.z,
                    visibility=getattr(lm, "visibility", None),
                )
                for lm in hand_lms
            ]
            all_hand_landmarks.append(lm_list)

            if results.handedness and idx < len(results.handedness):
                label = results.handedness[idx][0].category_name
                handedness_list.append(label)
            else:
                handedness_list.append("Unknown")

        # Classify using word-level model (both hands, temporal)
        primary_landmarks = all_hand_landmarks[0]
        secondary_landmarks = all_hand_landmarks[1] if len(all_hand_landmarks) > 1 else None

        if self.word_classifier:
            buf = self.word_classifier.buffers[client_id]
            logger.info(
                "Hands: %d | Buffer: %d/%d | Cooldown: %d",
                len(all_hand_landmarks), len(buf.frames) + 1, buf.max_frames, buf.cooldown_frames
            )
            word_result = self.word_classifier.process_frame(
                primary_landmarks, client_id, secondary_landmarks
            )
            if word_result:
                word, word_confidence = word_result
                processing_time = (time.time() - start_time) * 1000
                return ProcessedSignResult(
                    gesture=word,
                    text=word,
                    confidence=word_confidence,
                    landmarks=all_hand_landmarks,
                    is_final=True,
                    processing_time_ms=round(processing_time, 2),
                    handedness=handedness_list,
                    timestamp=int(time.time() * 1000),
                )

        # No word detected (buffer filling, no motion, or no model)
        processing_time = (time.time() - start_time) * 1000
        return ProcessedSignResult(
            gesture="none",
            text="",
            confidence=0.0,
            landmarks=all_hand_landmarks,
            is_final=False,
            processing_time_ms=round(processing_time, 2),
            handedness=handedness_list,
            timestamp=int(time.time() * 1000),
        )

    def _empty_result(self, start_time: float) -> ProcessedSignResult:
        """Return a result indicating no hands were detected."""
        processing_time = (time.time() - start_time) * 1000
        return ProcessedSignResult(
            gesture="none",
            text="",
            confidence=0.0,
            landmarks=[],
            is_final=False,
            processing_time_ms=round(processing_time, 2),
            handedness=[],
            timestamp=int(time.time() * 1000),
        )
