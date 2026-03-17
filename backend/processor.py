"""
Sign Language Processor
Uses MediaPipe Face, Hand, and Pose landmarkers with the 1st-place
Kaggle GISLR TFLite model for ASL word recognition.
"""

import base64
import logging
import os
import time
from typing import List, Optional

import cv2
import numpy as np
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision import (
    FaceLandmarker,
    FaceLandmarkerOptions,
    HandLandmarker,
    HandLandmarkerOptions,
    PoseLandmarker,
    PoseLandmarkerOptions,
)
from mediapipe.tasks.python.vision.core.image import Image as MpImage

from models import HandLandmark, ProcessedSignResult, SignLanguage
from sentence_builder import SentenceBuilder
from word_classifier import WordClassifier

HAND_MODEL_PATH = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")
FACE_MODEL_PATH = os.path.join(os.path.dirname(__file__), "face_landmarker.task")
POSE_MODEL_PATH = os.path.join(os.path.dirname(__file__), "pose_landmarker.task")

logger = logging.getLogger(__name__)


class SignLanguageProcessor:
    """Processes camera frames to detect landmarks and classify ASL words."""

    def __init__(self):
        self.hand_detector: Optional[HandLandmarker] = None
        self.face_detector: Optional[FaceLandmarker] = None
        self.pose_detector: Optional[PoseLandmarker] = None
        self.word_classifier: Optional[WordClassifier] = None
        self.sentence_builder: SentenceBuilder = SentenceBuilder(pause_threshold=2.0)
        self._initialized = False

    def initialize(self) -> None:
        """Initialize all MediaPipe landmarkers and the word classifier."""
        if self._initialized:
            return

        # Hand landmarker
        if not os.path.exists(HAND_MODEL_PATH):
            raise FileNotFoundError(
                f"Hand landmarker model not found at {HAND_MODEL_PATH}."
            )
        self.hand_detector = HandLandmarker.create_from_options(
            HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=HAND_MODEL_PATH),
                num_hands=2,
                min_hand_detection_confidence=0.5,
                min_hand_presence_confidence=0.5,
                min_tracking_confidence=0.5,
            )
        )

        # Face landmarker
        if os.path.exists(FACE_MODEL_PATH):
            self.face_detector = FaceLandmarker.create_from_options(
                FaceLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=FACE_MODEL_PATH),
                    num_faces=1,
                    min_face_detection_confidence=0.5,
                    min_face_presence_confidence=0.5,
                    min_tracking_confidence=0.5,
                )
            )
            logger.info("Face landmarker loaded")
        else:
            logger.warning("Face landmarker model not found at %s", FACE_MODEL_PATH)

        # Pose landmarker
        if os.path.exists(POSE_MODEL_PATH):
            self.pose_detector = PoseLandmarker.create_from_options(
                PoseLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=POSE_MODEL_PATH),
                    num_poses=1,
                    min_pose_detection_confidence=0.5,
                    min_pose_presence_confidence=0.5,
                    min_tracking_confidence=0.5,
                )
            )
            logger.info("Pose landmarker loaded")
        else:
            logger.warning("Pose landmarker model not found at %s", POSE_MODEL_PATH)

        # Word classifier (1st place TFLite model)
        self.word_classifier = WordClassifier()
        try:
            self.word_classifier.load()
            logger.info("Word classifier loaded")
        except FileNotFoundError as e:
            logger.warning("Word classifier not available: %s", e)
            self.word_classifier = None

        self._initialized = True
        logger.info("SignLanguageProcessor initialized")

    def cleanup(self) -> None:
        """Release MediaPipe resources."""
        if self.hand_detector:
            self.hand_detector.close()
            self.hand_detector = None
        if self.face_detector:
            self.face_detector.close()
            self.face_detector = None
        if self.pose_detector:
            self.pose_detector.close()
            self.pose_detector = None
        self._initialized = False
        logger.info("SignLanguageProcessor cleaned up")

    async def process_image(
        self,
        image_data: str,
        language: SignLanguage = SignLanguage.ASL,
        client_id: str = "unknown",
    ) -> ProcessedSignResult:
        """Process a base64-encoded image and return gesture detection results."""
        if not self._initialized:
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
        mp_image = MpImage(image_format=1, data=rgb_frame)  # 1 = SRGB

        # Run all detectors
        hand_results = self.hand_detector.detect(mp_image) if self.hand_detector else None
        face_results = self.face_detector.detect(mp_image) if self.face_detector else None
        pose_results = self.pose_detector.detect(mp_image) if self.pose_detector else None

        # Extract hand landmarks for the response
        all_hand_landmarks: List[List[HandLandmark]] = []
        handedness_list: List[str] = []

        # Separate left/right hand landmarks for the classifier
        left_hand_lms = None
        right_hand_lms = None

        if hand_results and hand_results.hand_landmarks:
            for idx, hand_lms in enumerate(hand_results.hand_landmarks):
                lm_list = [
                    HandLandmark(
                        x=lm.x, y=lm.y, z=lm.z,
                        visibility=getattr(lm, "visibility", None),
                    )
                    for lm in hand_lms
                ]
                all_hand_landmarks.append(lm_list)

                label = "Unknown"
                if hand_results.handedness and idx < len(hand_results.handedness):
                    label = hand_results.handedness[idx][0].category_name
                handedness_list.append(label)

                # MediaPipe returns "Left"/"Right" from camera perspective
                # which is mirrored — "Left" label = user's right hand
                if label == "Left":
                    right_hand_lms = hand_lms
                elif label == "Right":
                    left_hand_lms = hand_lms

        # If no hands detected, return empty
        if not all_hand_landmarks:
            return self._empty_result(start_time)

        # Extract face landmarks (first face)
        face_lms = None
        if face_results and face_results.face_landmarks:
            face_lms = face_results.face_landmarks[0]

        # Extract pose landmarks (first person)
        pose_lms = None
        if pose_results and pose_results.pose_landmarks:
            pose_lms = pose_results.pose_landmarks[0]

        # Classify using the TFLite model
        if self.word_classifier:
            buf = self.word_classifier.buffers[client_id]
            logger.info(
                "Hands: %d | Face: %s | Pose: %s | Buffer: %d | Cooldown: %d",
                len(all_hand_landmarks),
                "yes" if face_lms else "no",
                "yes" if pose_lms else "no",
                len(buf.frames) + 1,
                buf.cooldown_frames,
            )
            word_result = self.word_classifier.process_frame(
                face_landmarks=face_lms,
                left_hand_landmarks=left_hand_lms,
                right_hand_landmarks=right_hand_lms,
                pose_landmarks=pose_lms,
                client_id=client_id,
            )
            if word_result:
                word, word_confidence = word_result
                self.sentence_builder.add_word(client_id, word, word_confidence)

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
                    sentence=self.sentence_builder.get_partial(client_id),
                    sentence_final=False,
                )

        # Check if a pause has occurred (sentence boundary)
        sentence_result = self.sentence_builder.check_pause(client_id)
        if sentence_result:
            sentence_text, sentence_confidence = sentence_result
            processing_time = (time.time() - start_time) * 1000
            return ProcessedSignResult(
                gesture="none",
                text=sentence_text,
                confidence=sentence_confidence,
                landmarks=all_hand_landmarks,
                is_final=False,
                processing_time_ms=round(processing_time, 2),
                handedness=handedness_list,
                timestamp=int(time.time() * 1000),
                sentence=sentence_text,
                sentence_final=True,
            )

        # No word detected yet (buffer filling, no motion, or cooldown)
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
            sentence=self.sentence_builder.get_partial(client_id),
            sentence_final=False,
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
