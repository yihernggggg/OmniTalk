"""
Grammar Corrector — converts raw ASL gloss into natural English.

Uses a pre-trained T5 model (vennify/t5-base-grammar-correction) that runs
locally on CPU. The model downloads automatically on first use (~250MB)
and is cached by HuggingFace for subsequent runs.
"""

import logging

logger = logging.getLogger(__name__)


class GrammarCorrector:
    """Wraps a T5 grammar correction model for local inference."""

    def __init__(self, model_name: str = "vennify/t5-base-grammar-correction"):
        self.model_name = model_name
        self.tokenizer = None
        self.model = None

    def load(self) -> None:
        """Lazy-load the model and tokenizer on first use."""
        if self.model is not None:
            return

        logger.info("Loading grammar correction model: %s", self.model_name)
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
        self.model.eval()
        logger.info("Grammar correction model loaded")

    def correct(self, text: str) -> str:
        """Correct grammar of a raw sentence and return natural English.

        Falls back to the original text if correction fails.
        """
        if not text.strip():
            return text

        try:
            self.load()

            input_text = f"grammar: {text}"
            inputs = self.tokenizer(
                input_text,
                return_tensors="pt",
                max_length=128,
                truncation=True,
            )
            outputs = self.model.generate(
                **inputs,
                max_length=128,
                num_beams=4,
                early_stopping=True,
            )
            corrected = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            logger.info("Grammar: \"%s\" -> \"%s\"", text, corrected)
            return corrected
        except Exception as e:
            logger.error("Grammar correction failed: %s", e)
            return text
