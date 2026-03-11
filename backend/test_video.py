"""
Test the word classifier on a video file.

Usage:
    python test_video.py path/to/video.mp4
"""

import sys
import os

import cv2
import numpy as np
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions
from mediapipe.tasks.python.vision.core.image import Image as MpImage

from word_classifier import WordClassifier, normalize_both_hands, SEQ_LENGTH

MODEL_PATH = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")
WORD_MODEL_PATH = os.path.join(os.path.dirname(__file__), "asl_word_model.pt")


class LandmarkProxy:
    def __init__(self, x, y, z):
        self.x = x
        self.y = y
        self.z = z


def main():
    if len(sys.argv) < 2:
        print("Usage: python test_video.py <video_path>")
        sys.exit(1)

    video_path = sys.argv[1]
    if not os.path.exists(video_path):
        print(f"Video not found: {video_path}")
        sys.exit(1)

    # Init MediaPipe
    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        num_hands=2,
        min_hand_detection_confidence=0.3,
        min_hand_presence_confidence=0.3,
    )
    detector = HandLandmarker.create_from_options(options)

    # Init word classifier (bypass buffer, run directly on sequence)
    classifier = WordClassifier(WORD_MODEL_PATH)
    classifier.load()

    # Read video
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Video: {video_path}")
    print(f"FPS: {fps}, Total frames: {total_frames}")
    print(f"Duration: {total_frames / fps:.1f}s")
    print()

    # Extract landmarks from every frame
    all_features = []
    hands_detected = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = MpImage(image_format=1, data=rgb)

        try:
            results = detector.detect(mp_image)
        except Exception:
            all_features.append(np.zeros(126, dtype=np.float32))
            continue

        if not results.hand_landmarks:
            all_features.append(np.zeros(126, dtype=np.float32))
            continue

        hands_detected += 1
        primary = [LandmarkProxy(lm.x, lm.y, lm.z) for lm in results.hand_landmarks[0]]
        secondary = None
        if len(results.hand_landmarks) > 1:
            secondary = [LandmarkProxy(lm.x, lm.y, lm.z) for lm in results.hand_landmarks[1]]

        features = normalize_both_hands(primary, secondary)
        all_features.append(features)

    cap.release()
    detector.close()

    print(f"Frames processed: {len(all_features)}")
    print(f"Frames with hands: {hands_detected} ({100 * hands_detected / max(len(all_features), 1):.0f}%)")

    if not all_features:
        print("No frames extracted.")
        return

    # Run classification on the full sequence (sampled to 64 frames like training)
    import torch

    seq = np.array(all_features, dtype=np.float32)

    # Sample to 64 frames (matching training)
    if len(seq) > 64:
        indices = np.linspace(0, len(seq) - 1, 64, dtype=int)
        seq = seq[indices]
    elif len(seq) < 64:
        pad = np.zeros((64 - len(seq), 126), dtype=np.float32)
        seq = np.vstack([seq, pad])

    tensor = torch.tensor(seq, dtype=torch.float32).unsqueeze(0)

    with torch.no_grad():
        logits = classifier.model(tensor)
        probs = torch.softmax(logits, dim=1)[0]

    # Show top 5 predictions
    top5 = torch.topk(probs, 5)
    print("\nTop 5 predictions:")
    for i in range(5):
        idx = top5.indices[i].item()
        conf = top5.values[i].item()
        word = classifier.labels[idx]
        print(f"  {i + 1}. {word:20s} ({conf * 100:.1f}%)")


if __name__ == "__main__":
    main()
