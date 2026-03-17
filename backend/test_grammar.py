"""
Test T5 grammar correction on 100 ASL gloss sentences.
Run: python test_grammar.py
"""

import time
from grammar import GrammarCorrector

print("Loading T5 model...")
corrector = GrammarCorrector()
corrector.load()
print("Model loaded.\n")

gloss_sentences = [
    # Basic conversation
    "I go store",
    "you want coffee",
    "he like pizza",
    "she work hospital",
    "we go school tomorrow",
    "they eat lunch now",
    "I need help",
    "you understand me",
    "he not come today",
    "she finish homework",

    # Questions
    "where you live",
    "what your name",
    "how old you",
    "why you late",
    "when meeting start",
    "who your teacher",
    "how many people come",
    "what time lunch",
    "where bathroom",
    "you have question",

    # Time expressions
    "yesterday I go doctor",
    "tomorrow we have test",
    "last week he travel",
    "next month she graduate",
    "every day I practice",
    "long time ago I learn sign",
    "recently he change job",
    "soon we move new house",
    "already I finish work",
    "not yet she arrive",

    # Descriptions
    "my car red",
    "that building tall",
    "food very delicious",
    "weather today cold",
    "room too dark",
    "book very interesting",
    "movie long boring",
    "road very busy",
    "baby very cute",
    "test really hard",

    # Emotions and states
    "I feel tired",
    "she very happy",
    "he look angry",
    "we all excited",
    "I worry about exam",
    "she miss her family",
    "he feel sick",
    "I surprise see you",
    "they very proud",
    "I confuse about schedule",

    # Requests and commands
    "please help me",
    "give me water",
    "open door please",
    "close window",
    "wait me",
    "tell me again",
    "show me how",
    "bring book please",
    "stop talk",
    "come here",

    # Work and school
    "I have meeting three oclock",
    "deadline next friday",
    "boss want report",
    "project almost done",
    "I need more time",
    "class cancel today",
    "teacher explain again",
    "homework due tomorrow",
    "I study all night",
    "exam very difficult",

    # Social
    "nice meet you",
    "long time no see",
    "congratulations your promotion",
    "sorry I late",
    "thank you help me",
    "see you tomorrow",
    "have good weekend",
    "happy birthday you",
    "welcome our team",
    "good luck your interview",

    # Complex sentences
    "I think rain later",
    "she say meeting cancel",
    "he ask me help him",
    "we need finish before friday",
    "I want learn more sign language",
    "she tell me she move next month",
    "if rain we stay inside",
    "because traffic I late",
    "after lunch we continue meeting",
    "before go home I finish report",

    # Professional meeting context
    "let discuss budget",
    "I disagree that plan",
    "we need more resource",
    "client want change deadline",
    "revenue increase last quarter",
    "I propose we hire more people",
    "any question before we end",
    "next step assign task everyone",
    "I share screen now",
    "please mute your microphone",
]

print(f"Testing {len(gloss_sentences)} ASL gloss sentences...\n")
print(f"{'#':<4} {'RAW GLOSS':<45} {'CORRECTED':<50}")
print("-" * 100)

times = []
for i, gloss in enumerate(gloss_sentences):
    t0 = time.time()
    corrected = corrector.correct(gloss)
    dt = time.time() - t0
    times.append(dt)

    changed = " *" if corrected.lower() != gloss.lower() else ""
    print(f"{i+1:<4} {gloss:<45} {corrected:<50}{changed}")

print("-" * 100)
print(f"\nResults:")
print(f"  Total sentences: {len(gloss_sentences)}")
print(f"  Avg correction time: {sum(times)/len(times)*1000:.0f}ms")
print(f"  Max correction time: {max(times)*1000:.0f}ms")
print(f"  Min correction time: {min(times)*1000:.0f}ms")
print(f"  (* = changed from original)")
