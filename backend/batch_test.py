"""
Batch test the word classifier on WLASL videos whose gloss matches the model's vocabulary.

Usage:
    python batch_test.py
"""

import json
import os
import sys

import cv2
import numpy as np
import torch
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions
from mediapipe.tasks.python.vision.core.image import Image as MpImage

from word_classifier import WordClassifier, normalize_both_hands

WLASL_JSON = os.path.expanduser("~/Downloads/WLASL/start_kit/WLASL_v0.3.json")
WLASL_VIDEOS = os.path.expanduser("~/Downloads/WLASL/start_kit/raw_videos")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")
WORD_MODEL_PATH = os.path.join(os.path.dirname(__file__), "asl_word_model.pt")


class LandmarkProxy:
    def __init__(self, x, y, z):
        self.x = x
        self.y = y
        self.z = z


def extract_features(video_path, detector):
    """Extract hand landmark features from a video file."""
    cap = cv2.VideoCapture(video_path)
    features = []
    hands_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = MpImage(image_format=1, data=rgb)

        try:
            results = detector.detect(mp_image)
        except Exception:
            features.append(np.zeros(126, dtype=np.float32))
            continue

        if not results.hand_landmarks:
            features.append(np.zeros(126, dtype=np.float32))
            continue

        hands_count += 1
        primary = [LandmarkProxy(lm.x, lm.y, lm.z) for lm in results.hand_landmarks[0]]
        secondary = None
        if len(results.hand_landmarks) > 1:
            secondary = [LandmarkProxy(lm.x, lm.y, lm.z) for lm in results.hand_landmarks[1]]

        features.append(normalize_both_hands(primary, secondary))

    cap.release()
    return features, hands_count


def classify_sequence(features, classifier):
    """Run classification on extracted features."""
    seq = np.array(features, dtype=np.float32)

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

    top5_vals, top5_idx = torch.topk(probs, 5)
    results = []
    for i in range(5):
        idx = top5_idx[i].item()
        conf = top5_vals[i].item()
        word = classifier.labels[idx]
        results.append((word, conf))
    return results


def main():
    # Load WLASL JSON
    with open(WLASL_JSON, "r") as f:
        wlasl_data = json.load(f)

    # Load model to get vocabulary
    classifier = WordClassifier(WORD_MODEL_PATH)
    classifier.load()
    vocab = set(classifier.labels)

    # Find WLASL videos whose gloss is in our vocabulary
    matching = []
    for entry in wlasl_data:
        gloss = entry["gloss"].lower()
        if gloss in vocab:
            for inst in entry["instances"]:
                video_id = inst["video_id"]
                video_path = os.path.join(WLASL_VIDEOS, f"{video_id}.mp4")
                if os.path.exists(video_path):
                    matching.append((gloss, video_id, video_path))

    print(f"Model vocabulary: {len(vocab)} words")
    print(f"Matching WLASL videos found: {len(matching)}")

    if not matching:
        print("No matching videos found!")
        return

    # Show which words have videos
    words_with_videos = sorted(set(g for g, _, _ in matching))
    print(f"Words with videos ({len(words_with_videos)}): {', '.join(words_with_videos)}")
    print()

    # Init MediaPipe
    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        num_hands=2,
        min_hand_detection_confidence=0.3,
        min_hand_presence_confidence=0.3,
    )
    detector = HandLandmarker.create_from_options(options)

    # Test each video
    correct_top1 = 0
    correct_top5 = 0
    total = 0
    results_by_word = {}

    for gloss, video_id, video_path in matching:
        features, hands_count = extract_features(video_path, detector)

        if not features or hands_count < 3:
            print(f"  SKIP {video_id} ({gloss}) - only {hands_count} frames with hands")
            continue

        top5 = classify_sequence(features, classifier)
        pred_word = top5[0][0]
        pred_conf = top5[0][1]
        top5_words = [w for w, _ in top5]

        is_top1 = pred_word == gloss
        is_top5 = gloss in top5_words

        total += 1
        if is_top1:
            correct_top1 += 1
        if is_top5:
            correct_top5 += 1

        status = "OK" if is_top1 else ("top5" if is_top5 else "MISS")
        print(f"  [{status:4s}] {video_id} | true: {gloss:15s} | pred: {pred_word:15s} ({pred_conf*100:.1f}%) | top5: {', '.join(top5_words)}")

        if gloss not in results_by_word:
            results_by_word[gloss] = {"correct": 0, "total": 0}
        results_by_word[gloss]["total"] += 1
        if is_top1:
            results_by_word[gloss]["correct"] += 1

    detector.close()

    # Summary
    print(f"\n{'='*60}")
    print(f"RESULTS: {total} videos tested")
    print(f"  Top-1 accuracy: {correct_top1}/{total} ({100*correct_top1/max(total,1):.1f}%)")
    print(f"  Top-5 accuracy: {correct_top5}/{total} ({100*correct_top5/max(total,1):.1f}%)")

    print(f"\nPer-word breakdown:")
    for word in sorted(results_by_word.keys()):
        r = results_by_word[word]
        print(f"  {word:15s}: {r['correct']}/{r['total']}")


if __name__ == "__main__":
    main()
