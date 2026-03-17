"""
Sentence Builder — accumulates individual word predictions into sentences.

Uses pause detection (configurable threshold) to determine sentence boundaries.
Finalized sentences are passed through a T5 grammar correction model to
convert raw ASL gloss into natural English.
Each WebSocket client gets an independent sentence buffer.
"""

import logging
import time
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

from grammar import GrammarCorrector

logger = logging.getLogger(__name__)


class SentenceBuffer:
    """Per-client buffer that accumulates words into a sentence."""

    def __init__(self):
        self.words: List[Tuple[str, float]] = []  # (word, confidence)
        self.last_word_time: float = 0.0
        self.is_complete: bool = False

    def add_word(self, word: str, confidence: float) -> None:
        self.words.append((word, confidence))
        self.last_word_time = time.time()
        self.is_complete = False

    def get_partial(self) -> str:
        """Return the in-progress sentence as a space-joined string."""
        return " ".join(w for w, _ in self.words)

    def get_avg_confidence(self) -> float:
        if not self.words:
            return 0.0
        return sum(c for _, c in self.words) / len(self.words)

    def reset(self) -> None:
        self.words.clear()
        self.last_word_time = 0.0
        self.is_complete = False


class SentenceBuilder:
    """Collects words per client and detects sentence boundaries via pauses."""

    def __init__(self, pause_threshold: float = 2.0):
        self.pause_threshold = pause_threshold
        self.buffers: Dict[str, SentenceBuffer] = defaultdict(SentenceBuffer)
        self.corrector = GrammarCorrector()
        self.corrector.load()

    def add_word(self, client_id: str, word: str, confidence: float) -> None:
        """Add a recognized word to the client's sentence buffer."""
        buf = self.buffers[client_id]
        buf.add_word(word, confidence)
        logger.info(
            "Sentence [%s]: added '%s' -> \"%s\"",
            client_id, word, buf.get_partial(),
        )

    def check_pause(self, client_id: str) -> Optional[Tuple[str, float]]:
        """Check if enough time has passed to finalize the sentence.

        Returns (sentence, avg_confidence) if a pause was detected, None otherwise.
        """
        buf = self.buffers[client_id]

        if not buf.words or buf.is_complete:
            return None

        elapsed = time.time() - buf.last_word_time
        if elapsed >= self.pause_threshold:
            raw_sentence = buf.get_partial()
            avg_confidence = buf.get_avg_confidence()
            logger.info(
                "Sentence [%s]: pause detected (%.1fs), raw: \"%s\"",
                client_id, elapsed, raw_sentence,
            )
            sentence = self.corrector.correct(raw_sentence)
            buf.is_complete = True
            buf.reset()
            return (sentence, avg_confidence)

        return None

    def get_partial(self, client_id: str) -> str:
        """Return the current in-progress sentence for a client."""
        return self.buffers[client_id].get_partial()

    def reset_client(self, client_id: str) -> None:
        """Clear a client's sentence buffer."""
        self.buffers.pop(client_id, None)
