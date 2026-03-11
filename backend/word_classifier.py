"""
Word-level ASL Classifier

Uses a 1DCNN + Transformer to classify sequences of hand landmarks into
ASL words (250 signs from the Google ISLR Kaggle competition).

Both hands are used: 42 landmarks × 3 coords = 126 features per frame.
A sliding window of frames is buffered and classified when motion is detected.
"""

import logging
import math
import os
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

DEFAULT_MODEL_PATH = os.path.join(os.path.dirname(__file__), "asl_word_model.pt")

# Sequence settings
SEQ_LENGTH = 20  # Frames per sequence (~10 sec at 2 FPS)
HAND_LANDMARKS = 21
SINGLE_HAND_FEATURES = HAND_LANDMARKS * 3  # 63
BOTH_HANDS_FEATURES = HAND_LANDMARKS * 2 * 3  # 126


def normalize_hand(landmarks) -> np.ndarray:
    """Extract wrist-relative, scale-invariant features from 21 landmarks.

    Each landmark must have .x, .y, .z attributes.
    Returns a 1D array of 63 floats.
    """
    coords = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)
    wrist = coords[0].copy()
    coords -= wrist
    max_dist = np.max(np.linalg.norm(coords, axis=1))
    if max_dist > 0:
        coords /= max_dist
    return coords.flatten()


# Keep old name for backward compatibility with WLASL scripts
normalize_landmarks = normalize_hand


def normalize_both_hands(primary_landmarks, secondary_landmarks=None) -> np.ndarray:
    """Normalize landmarks for both hands into a single feature vector.

    Args:
        primary_landmarks: 21 landmarks from the first detected hand
        secondary_landmarks: 21 landmarks from the second hand (or None)

    Returns a 1D array of 126 floats (63 per hand).
    """
    primary = normalize_hand(primary_landmarks)

    if secondary_landmarks and len(secondary_landmarks) >= HAND_LANDMARKS:
        secondary = normalize_hand(secondary_landmarks)
    else:
        secondary = np.zeros(SINGLE_HAND_FEATURES, dtype=np.float32)

    return np.concatenate([primary, secondary])


# ──────────────────────────────────────────────────────────────────────
# Model Architecture: 1D CNN + Transformer (Kaggle ISLR style)
# ──────────────────────────────────────────────────────────────────────

class SignModel(nn.Module):
    """1DCNN + Transformer encoder for sequence-based ASL word recognition.

    Architecture (proven by Kaggle ISLR top solutions):
      1. Linear projection of per-frame features
      2. 1D Conv layers for local temporal patterns
      3. Positional encoding
      4. Transformer encoder for global temporal reasoning
      5. Global average pooling + classifier head
    """

    def __init__(self, input_size: int = BOTH_HANDS_FEATURES, d_model: int = 128,
                 nhead: int = 4, num_encoder_layers: int = 3, dim_feedforward: int = 256,
                 num_classes: int = 250, dropout: float = 0.3, max_seq_len: int = SEQ_LENGTH):
        super().__init__()
        self.d_model = d_model

        # Project input features to d_model dimensions
        self.input_proj = nn.Sequential(
            nn.Linear(input_size, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # 1D Conv for local temporal patterns (captures short movements)
        self.conv_block = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
            nn.BatchNorm1d(d_model),
            nn.ReLU(),
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
            nn.BatchNorm1d(d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # Positional encoding
        self.pos_encoding = nn.Parameter(torch.randn(1, max_seq_len, d_model) * 0.02)

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)

        # Classifier head
        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch, seq_len, input_size)
        batch_size, seq_len, _ = x.shape

        # Project to d_model
        x = self.input_proj(x)  # (batch, seq_len, d_model)

        # 1D Conv (needs channels-first)
        x = x.transpose(1, 2)  # (batch, d_model, seq_len)
        x = self.conv_block(x) + x  # Residual connection
        x = x.transpose(1, 2)  # (batch, seq_len, d_model)

        # Add positional encoding
        x = x + self.pos_encoding[:, :seq_len, :]

        # Transformer encoder
        x = self.transformer(x)  # (batch, seq_len, d_model)

        # Global average pooling over time
        x = x.mean(dim=1)  # (batch, d_model)

        # Classify
        x = self.classifier(x)  # (batch, num_classes)
        return x


# Keep old name for backward compatibility
SignLSTM = SignModel


# ──────────────────────────────────────────────────────────────────────
# Frame Buffer (per-client sliding window)
# ──────────────────────────────────────────────────────────────────────

class FrameBuffer:
    """Per-client sliding window buffer for landmark sequences."""

    def __init__(self, max_frames: int = SEQ_LENGTH):
        self.max_frames = max_frames
        self.frames: List[np.ndarray] = []
        self.last_prediction: Optional[str] = None
        self.prediction_count: int = 0
        self.cooldown_frames: int = 0

    def add_frame(self, features: np.ndarray) -> None:
        self.frames.append(features)
        if len(self.frames) > self.max_frames:
            self.frames.pop(0)
        if self.cooldown_frames > 0:
            self.cooldown_frames -= 1

    def is_ready(self) -> bool:
        return len(self.frames) >= self.max_frames and self.cooldown_frames == 0

    def get_sequence(self) -> np.ndarray:
        return np.array(self.frames[-self.max_frames:], dtype=np.float32)

    def set_cooldown(self, frames: int = 10) -> None:
        self.cooldown_frames = frames

    def has_motion(self, threshold: float = 0.015) -> bool:
        """Check if there's meaningful hand motion in the buffer."""
        if len(self.frames) < 5:
            return False
        recent = np.array(self.frames[-5:])
        variance = np.mean(np.var(recent, axis=0))
        return variance > threshold


# ──────────────────────────────────────────────────────────────────────
# Word Classifier (inference wrapper)
# ──────────────────────────────────────────────────────────────────────

class WordClassifier:
    """Wraps the trained model for word-level ASL recognition."""

    def __init__(self, model_path: str = DEFAULT_MODEL_PATH):
        self.model_path = model_path
        self.model: Optional[SignModel] = None
        self.labels: List[str] = []
        self.input_size: int = BOTH_HANDS_FEATURES
        self.buffers: Dict[str, FrameBuffer] = defaultdict(FrameBuffer)
        self.device = torch.device("cpu")

    def load(self) -> None:
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(
                f"Word classifier model not found at {self.model_path}. "
                "Run backend/training/train_kaggle.py first."
            )

        checkpoint = torch.load(self.model_path, map_location=self.device, weights_only=False)
        self.labels = checkpoint["labels"]
        self.input_size = checkpoint.get("input_size", BOTH_HANDS_FEATURES)

        self.model = SignModel(
            input_size=self.input_size,
            d_model=checkpoint.get("d_model", 128),
            nhead=checkpoint.get("nhead", 4),
            num_encoder_layers=checkpoint.get("num_encoder_layers", 3),
            num_classes=len(self.labels),
            max_seq_len=checkpoint.get("max_seq_len", 64),
        )
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()
        self.model.to(self.device)

        logger.info(
            "Word classifier loaded: %d classes, d_model=%d, input=%d",
            len(self.labels),
            checkpoint.get("d_model", 128),
            self.input_size,
        )

    def process_frame(self, landmarks, client_id: str = "default",
                      secondary_landmarks=None) -> Optional[Tuple[str, float]]:
        """Add a frame to the client's buffer and attempt classification.

        Args:
            landmarks: Primary hand landmarks (21 landmarks with .x, .y, .z)
            client_id: Client identifier for buffer management
            secondary_landmarks: Second hand landmarks if detected (or None)

        Returns (word, confidence) if a word is detected, None otherwise.
        """
        if self.model is None:
            self.load()

        # Use both hands if available, otherwise pad second hand with zeros
        if self.input_size == BOTH_HANDS_FEATURES:
            features = normalize_both_hands(landmarks, secondary_landmarks)
        else:
            features = normalize_hand(landmarks)

        buf = self.buffers[client_id]
        buf.add_frame(features)

        if not buf.is_ready():
            return None

        if not buf.has_motion():
            logger.info("No motion detected, skipping classification")
            return None

        # Run inference
        seq = buf.get_sequence()
        tensor = torch.tensor(seq, dtype=torch.float32).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=1)[0]
            best_idx = int(torch.argmax(probs))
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
            buf.set_cooldown(4)  # ~2 sec cooldown between detections
            buf.prediction_count = 0
            buf.last_prediction = None
            return (word, confidence)

        return None

    def reset_client(self, client_id: str) -> None:
        self.buffers.pop(client_id, None)
