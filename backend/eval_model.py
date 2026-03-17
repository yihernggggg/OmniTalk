"""
Evaluate the 1st-place TFLite model against the Kaggle training data.

Usage:
    python eval_model.py --input "C:/Users/chang/Downloads/asl-signs" --samples 500
"""

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import tensorflow as tf


def load_parquet_as_sequence(parquet_path: str) -> np.ndarray:
    """Load a parquet file into (num_frames, 543, 3) array.

    The Holistic layout:
      0-467:   face (468)
      468-488: left_hand (21)
      489-521: pose (33)
      522-542: right_hand (21)
    """
    df = pd.read_parquet(parquet_path)

    type_to_offset = {
        "face": 0,        # 0-467
        "left_hand": 468,  # 468-488
        "pose": 489,       # 489-521
        "right_hand": 522, # 522-542
    }

    frames = sorted(df["frame"].unique())
    num_frames = len(frames)
    frame_map = {f: i for i, f in enumerate(frames)}

    seq = np.full((num_frames, 543, 3), np.nan, dtype=np.float32)

    for _, row in df.iterrows():
        fi = frame_map[row["frame"]]
        lm_type = row["type"]
        lm_idx = int(row["landmark_index"])
        offset = type_to_offset.get(lm_type, None)
        if offset is None:
            continue
        idx = offset + lm_idx
        if idx < 543:
            seq[fi, idx] = [row["x"], row["y"], row["z"]]

    return seq


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to asl-signs dataset")
    parser.add_argument("--samples", type=int, default=500, help="Number of samples to test")
    parser.add_argument("--model", default="model.tflite", help="TFLite model path")
    args = parser.parse_args()

    # Load label map
    label_map_path = os.path.join(args.input, "sign_to_prediction_index_map.json")
    with open(label_map_path) as f:
        sign_to_idx = json.load(f)
    idx_to_sign = {v: k for k, v in sign_to_idx.items()}

    # Load train.csv
    train_csv = pd.read_csv(os.path.join(args.input, "train.csv"))
    print(f"Total samples: {len(train_csv)}")

    # Sample randomly
    samples = train_csv.sample(n=min(args.samples, len(train_csv)), random_state=42)

    # Load TFLite model
    interpreter = tf.lite.Interpreter(model_path=args.model)
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    correct = 0
    top5_correct = 0
    total = 0
    errors = []
    times = []

    for i, (_, row) in enumerate(samples.iterrows()):
        parquet_path = os.path.join(args.input, row["path"])
        true_sign = row["sign"]

        if not os.path.exists(parquet_path):
            continue

        try:
            seq = load_parquet_as_sequence(parquet_path)
        except Exception as e:
            print(f"  Error loading {parquet_path}: {e}")
            continue

        # Run inference
        t0 = time.time()
        interpreter.resize_tensor_input(input_details[0]["index"], seq.shape)
        interpreter.allocate_tensors()
        interpreter.set_tensor(input_details[0]["index"], seq)
        interpreter.invoke()
        output = interpreter.get_tensor(output_details[0]["index"])
        dt = time.time() - t0
        times.append(dt)

        # Get prediction
        probs = np.exp(output - np.max(output))
        probs /= probs.sum()
        pred_idx = int(np.argmax(probs))
        pred_sign = idx_to_sign[pred_idx]
        confidence = float(probs[pred_idx])

        top5_indices = np.argsort(probs)[-5:][::-1]
        top5_signs = [idx_to_sign[j] for j in top5_indices]

        total += 1
        if pred_sign == true_sign:
            correct += 1
        else:
            errors.append((true_sign, pred_sign, confidence))

        if true_sign in top5_signs:
            top5_correct += 1

        if (i + 1) % 50 == 0:
            acc = correct / total * 100
            top5_acc = top5_correct / total * 100
            avg_ms = np.mean(times) * 1000
            print(f"[{i+1}/{len(samples)}] Top-1: {acc:.1f}% | Top-5: {top5_acc:.1f}% | Avg: {avg_ms:.0f}ms")

    # Final results
    print("\n" + "=" * 60)
    print(f"RESULTS ({total} samples)")
    print(f"=" * 60)
    print(f"Top-1 Accuracy: {correct}/{total} = {correct/total*100:.1f}%")
    print(f"Top-5 Accuracy: {top5_correct}/{total} = {top5_correct/total*100:.1f}%")
    print(f"Avg inference time: {np.mean(times)*1000:.0f}ms")
    print(f"Median inference time: {np.median(times)*1000:.0f}ms")

    if errors:
        print(f"\nSample misclassifications (first 20):")
        for true, pred, conf in errors[:20]:
            print(f"  {true:>15s} -> {pred:<15s} ({conf:.2f})")


if __name__ == "__main__":
    main()
