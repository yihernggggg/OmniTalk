"""
Train the word-level ASL classifier on Google ISLR Kaggle data.

Usage:
    python training/train_kaggle.py

Reads kaggle_landmarks.npz (from prepare_kaggle.py), trains a
1DCNN+Transformer model, evaluates it, and saves to asl_word_model.pt.
"""

import os
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from word_classifier import SignModel, BOTH_HANDS_FEATURES, SEQ_LENGTH

DATASET_PATH = os.path.join(os.path.dirname(__file__), "kaggle_landmarks.npz")
MODEL_OUTPUT_PATH = os.path.join(os.path.dirname(__file__), "..", "asl_word_model.pt")

# Model hyperparameters
D_MODEL = 128
NHEAD = 4
NUM_ENCODER_LAYERS = 3
DIM_FEEDFORWARD = 256
DROPOUT = 0.3

# Training hyperparameters
BATCH_SIZE = 64
LEARNING_RATE = 0.0005
EPOCHS = 60
PATIENCE = 10


def main():
    if not os.path.exists(DATASET_PATH):
        print(f"Error: Dataset not found at {DATASET_PATH}")
        print("Run prepare_kaggle.py first.")
        sys.exit(1)

    # Load dataset
    data = np.load(DATASET_PATH, allow_pickle=True)
    X = data["X"]  # (num_samples, seq_length, features)
    y = data["y"]  # (num_samples,)
    print(f"Loaded dataset: {X.shape[0]} sequences, shape {X.shape[1:]}")

    # Build label mapping
    labels = sorted(set(y))
    label_to_idx = {label: i for i, label in enumerate(labels)}
    y_idx = np.array([label_to_idx[label] for label in y])
    print(f"Classes ({len(labels)}): {labels[:10]}... (showing first 10)")

    # Filter classes with too few samples
    min_samples = 5
    class_counts = np.bincount(y_idx, minlength=len(labels))
    valid_mask = np.array([class_counts[label_to_idx[l]] >= min_samples for l in y])
    if valid_mask.sum() < len(y):
        removed = len(y) - valid_mask.sum()
        print(f"Filtering {removed} samples from classes with < {min_samples} examples")
        X = X[valid_mask]
        y = y[valid_mask]
        labels = sorted(set(y))
        label_to_idx = {label: i for i, label in enumerate(labels)}
        y_idx = np.array([label_to_idx[label] for label in y])
        print(f"Remaining: {len(labels)} classes, {len(X)} sequences")

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_idx, test_size=0.15, random_state=42, stratify=y_idx
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.12, random_state=42, stratify=y_train
    )
    print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # DataLoaders
    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_train, dtype=torch.float32),
                      torch.tensor(y_train, dtype=torch.long)),
        batch_size=BATCH_SIZE, shuffle=True, drop_last=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.tensor(X_val, dtype=torch.float32),
                      torch.tensor(y_val, dtype=torch.long)),
        batch_size=BATCH_SIZE,
    )
    test_loader = DataLoader(
        TensorDataset(torch.tensor(X_test, dtype=torch.float32),
                      torch.tensor(y_test, dtype=torch.long)),
        batch_size=BATCH_SIZE,
    )

    # Create model
    input_size = X.shape[2]
    model = SignModel(
        input_size=input_size,
        d_model=D_MODEL,
        nhead=NHEAD,
        num_encoder_layers=NUM_ENCODER_LAYERS,
        dim_feedforward=DIM_FEEDFORWARD,
        num_classes=len(labels),
        dropout=DROPOUT,
        max_seq_len=X.shape[1],
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    # Training loop
    best_val_acc = 0.0
    patience_counter = 0

    for epoch in range(EPOCHS):
        # Train
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            train_loss += loss.item() * batch_X.size(0)
            _, predicted = outputs.max(1)
            train_correct += predicted.eq(batch_y).sum().item()
            train_total += batch_y.size(0)

        scheduler.step()

        # Validate
        model.eval()
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                outputs = model(batch_X)
                _, predicted = outputs.max(1)
                val_correct += predicted.eq(batch_y).sum().item()
                val_total += batch_y.size(0)

        train_acc = train_correct / train_total
        val_acc = val_correct / val_total
        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch {epoch + 1:3d}/{EPOCHS} | "
            f"Train Acc: {train_acc:.3f} | "
            f"Val Acc: {val_acc:.3f} | "
            f"LR: {current_lr:.6f}"
        )

        # Save best model (by validation accuracy)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "labels": labels,
                "input_size": input_size,
                "d_model": D_MODEL,
                "nhead": NHEAD,
                "num_encoder_layers": NUM_ENCODER_LAYERS,
                "max_seq_len": X.shape[1],
            }, MODEL_OUTPUT_PATH)
            print(f"  → Saved best model (val_acc={val_acc:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f"\nEarly stopping at epoch {epoch + 1}")
                break

    # Load best model for final evaluation
    checkpoint = torch.load(MODEL_OUTPUT_PATH, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    all_preds = []
    all_targets = []

    with torch.no_grad():
        for batch_X, batch_y in test_loader:
            batch_X = batch_X.to(device)
            outputs = model(batch_X)
            _, predicted = outputs.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(batch_y.numpy())

    pred_labels = [labels[p] for p in all_preds]
    true_labels = [labels[t] for t in all_targets]

    accuracy = accuracy_score(true_labels, pred_labels)
    print(f"\nTest Accuracy: {accuracy:.4f} ({accuracy * 100:.1f}%)")
    print(f"Best Val Accuracy: {best_val_acc:.4f}")
    print("\nClassification Report (top 20 classes):")
    # Show report for top 20 most common classes to keep output readable
    top_classes = [labels[i] for i in np.argsort(class_counts)[-20:]]
    print(classification_report(true_labels, pred_labels, labels=top_classes, zero_division=0))

    model_size = os.path.getsize(MODEL_OUTPUT_PATH) / 1024 / 1024
    print(f"Model saved to {MODEL_OUTPUT_PATH} ({model_size:.1f} MB)")


if __name__ == "__main__":
    main()
