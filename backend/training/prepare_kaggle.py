"""
Prepare word-level ASL dataset from Google Isolated Sign Language Recognition
(Kaggle competition) data.

The Kaggle dataset contains pre-extracted MediaPipe landmarks in parquet files,
so NO video processing is needed — this is much faster than WLASL.

Setup:
    1. Go to https://www.kaggle.com/competitions/asl-signs/data
    2. Accept the competition rules and download the dataset
    3. Extract so you have:
       asl-signs/
         train_landmark_files/
           <participant_id>/
             <sequence_id>.parquet
         train.csv
         sign_to_prediction_index_map.json

Usage:
    python training/prepare_kaggle.py --input path/to/asl-signs

Output: training/kaggle_landmarks.npz
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

# Landmark indices for hands in the Kaggle dataset
# Left hand: landmarks 468-488 (21 landmarks)
# Right hand: landmarks 522-542 (21 landmarks)
# We use both hands = 42 landmarks × 3 coords = 126 features per frame
HAND_LANDMARKS = 21
BOTH_HANDS_FEATURES = HAND_LANDMARKS * 2 * 3  # 126

# Fixed sequence length (pad or truncate)
MAX_SEQ_LENGTH = 64


def normalize_hand_coords(coords: np.ndarray) -> np.ndarray:
    """Wrist-relative, scale-invariant normalization for 21 landmarks.

    This must match word_classifier.normalize_hand() exactly so that
    training and inference use the same feature distribution.

    Args:
        coords: (21, 3) array of x, y, z values

    Returns: flattened (63,) normalized array
    """
    coords = coords.copy()
    wrist = coords[0].copy()
    coords -= wrist
    max_dist = np.max(np.linalg.norm(coords, axis=1))
    if max_dist > 0:
        coords /= max_dist
    return coords.flatten()


def process_parquet(parquet_path: str) -> np.ndarray:
    """Extract hand landmark sequence from a parquet file.

    Returns a (MAX_SEQ_LENGTH, 126) array, or None if data is unusable.
    """
    try:
        df = pd.read_parquet(parquet_path)
    except Exception:
        return None

    # Get unique frames
    frames = sorted(df["frame"].unique())
    if len(frames) < 3:
        return None

    sequence = []

    for frame_num in frames:
        frame_data = df[df["frame"] == frame_num]

        # Extract left hand landmarks
        left_hand = frame_data[frame_data["type"] == "left_hand"].sort_values("landmark_index")
        right_hand = frame_data[frame_data["type"] == "right_hand"].sort_values("landmark_index")

        # Get x, y, z for each hand, then normalize (wrist-relative, scale-invariant)
        if len(left_hand) >= HAND_LANDMARKS:
            lh_coords = left_hand[["x", "y", "z"]].values[:HAND_LANDMARKS].astype(np.float32)
            lh_coords = np.nan_to_num(lh_coords, nan=0.0)
            lh = normalize_hand_coords(lh_coords)
        else:
            lh = np.zeros(HAND_LANDMARKS * 3, dtype=np.float32)

        if len(right_hand) >= HAND_LANDMARKS:
            rh_coords = right_hand[["x", "y", "z"]].values[:HAND_LANDMARKS].astype(np.float32)
            rh_coords = np.nan_to_num(rh_coords, nan=0.0)
            rh = normalize_hand_coords(rh_coords)
        else:
            rh = np.zeros(HAND_LANDMARKS * 3, dtype=np.float32)

        # Combine both hands: 126 features
        frame_features = np.concatenate([lh, rh]).astype(np.float32)

        sequence.append(frame_features)

    sequence = np.array(sequence, dtype=np.float32)

    # Pad or truncate to fixed length
    if len(sequence) > MAX_SEQ_LENGTH:
        # Evenly sample frames
        indices = np.linspace(0, len(sequence) - 1, MAX_SEQ_LENGTH, dtype=int)
        sequence = sequence[indices]
    elif len(sequence) < MAX_SEQ_LENGTH:
        # Pad with zeros
        pad = np.zeros((MAX_SEQ_LENGTH - len(sequence), BOTH_HANDS_FEATURES), dtype=np.float32)
        sequence = np.vstack([sequence, pad])

    return sequence


def main():
    parser = argparse.ArgumentParser(description="Prepare Kaggle ISLR dataset")
    parser.add_argument(
        "--input", required=True,
        help="Path to extracted asl-signs/ folder",
    )
    args = parser.parse_args()

    train_csv = os.path.join(args.input, "train.csv")
    sign_map_file = os.path.join(args.input, "sign_to_prediction_index_map.json")
    landmark_dir = os.path.join(args.input, "train_landmark_files")

    for path, name in [(train_csv, "train.csv"), (sign_map_file, "sign map"), (landmark_dir, "landmarks dir")]:
        if not os.path.exists(path):
            print(f"Error: {name} not found at {path}")
            sys.exit(1)

    # Load label mapping
    with open(sign_map_file, "r") as f:
        sign_map = json.load(f)
    print(f"Sign vocabulary: {len(sign_map)} words")

    # Load training metadata
    train_df = pd.read_csv(train_csv)
    print(f"Total training sequences: {len(train_df)}")

    all_sequences = []
    all_labels = []
    skipped = 0

    for idx, row in train_df.iterrows():
        participant_id = str(row["participant_id"])
        sequence_id = str(row["sequence_id"])
        sign = row["sign"]

        parquet_path = os.path.join(landmark_dir, participant_id, f"{sequence_id}.parquet")
        if not os.path.exists(parquet_path):
            skipped += 1
            continue

        seq = process_parquet(parquet_path)
        if seq is not None and seq.shape == (MAX_SEQ_LENGTH, BOTH_HANDS_FEATURES):
            all_sequences.append(seq)
            all_labels.append(sign)

        if (idx + 1) % 1000 == 0:
            print(f"  Processed {idx + 1}/{len(train_df)} sequences ({len(all_sequences)} valid)")

    if not all_sequences:
        print("Error: No sequences extracted.")
        sys.exit(1)

    X = np.array(all_sequences, dtype=np.float32)
    y = np.array(all_labels)

    output_path = os.path.join(os.path.dirname(__file__), "kaggle_landmarks.npz")
    np.savez(output_path, X=X, y=y)

    # Print stats
    labels, counts = np.unique(y, return_counts=True)
    print(f"\nDataset saved to {output_path}")
    print(f"Total sequences: {len(X)}")
    print(f"Sequence shape: {X.shape}")
    print(f"Classes: {len(labels)}")
    print(f"Skipped (missing parquet): {skipped}")
    print(f"Avg samples per class: {np.mean(counts):.1f}")
    print(f"Min samples per class: {np.min(counts)} ({labels[np.argmin(counts)]})")
    print(f"Max samples per class: {np.max(counts)} ({labels[np.argmax(counts)]})")


if __name__ == "__main__":
    main()
