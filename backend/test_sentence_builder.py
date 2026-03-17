"""
Manual test for SentenceBuilder with T5 grammar correction.
Run: python test_sentence_builder.py

First run will download the T5 model (~250MB). Subsequent runs use the cache.
"""

import time
from sentence_builder import SentenceBuilder

print("Initializing SentenceBuilder (T5 model loads on first sentence)...\n")
builder = SentenceBuilder(pause_threshold=2.0)
client = "test-client"

# Simulate ASL gloss sequences that need grammar correction
words = [
    ("I", 0.90),
    ("go", 0.87),
    ("store", 0.93),
    ("tomorrow", 0.88),
    None,  # pause (wait 2.5s)
    ("meeting", 0.91),
    ("cancel", 0.85),
    ("tomorrow", 0.89),
    None,  # pause (wait 2.5s)
]

for entry in words:
    if entry is None:
        print("\n--- Pausing for 2.5 seconds (simulating no signing) ---\n")
        start = time.time()
        while time.time() - start < 2.5:
            result = builder.check_pause(client)
            if result:
                sentence, confidence = result
                print(f"  CORRECTED SENTENCE: \"{sentence}\" (avg confidence: {confidence:.2f})")
            time.sleep(0.15)
    else:
        word, confidence = entry
        builder.add_word(client, word, confidence)
        print(f"  Added word: '{word}' ({confidence:.2f})")
        print(f"  Partial (raw): \"{builder.get_partial(client)}\"")
        time.sleep(0.3)

# Final check
result = builder.check_pause(client)
if result:
    sentence, confidence = result
    print(f"\n  CORRECTED SENTENCE: \"{sentence}\" (avg confidence: {confidence:.2f})")

print("\nDone.")
