import re
from collections import Counter
from pathlib import Path

import pandas as pd
import spacy

PROC = Path("data/processed")

# Aspect categories and the words/phrases that signal them
ASPECTS = {
    "battery": ["battery", "batteries", "battery life", "drains", "drain", "lasts all day", "power"],
    "charging": ["charger", "charging", "charge", "charges", "charged", "cable", "usb"],
    "camera": ["camera", "cameras", "photo", "photos", "picture", "pictures", "selfie", "lens", "flash", "video"],
    "screen": ["screen", "display", "touchscreen", "touch screen", "resolution", "brightness", "lcd", "amoled", "pixels"],
    "performance": ["performance", "speed", "lag", "laggy", "processor", "ram", "freeze", "freezes",
                    "freezing", "crash", "crashes", "responsive", "slow", "fast"],
    "price": ["price", "cost", "money", "value", "cheap", "expensive", "worth", "affordable",
              "bargain", "overpriced", "pricey"],
    "design": ["design", "looks", "look", "build", "size", "weight", "sleek", "color", "colour",
               "slim", "bulky", "light", "heavy", "feel", "feels"],
    "software": ["software", "android", "ios", "app", "apps", "update", "updates", "interface",
                 "menu", "bloatware", "firmware", "operating system", "os"],
    "audio": ["sound", "speaker", "speakers", "volume", "audio", "microphone", "mic",
              "call quality", "ringtone", "headphone", "headphones", "earpiece"],
    "durability": ["durable", "durability", "broke", "broken", "crack", "cracked", "sturdy",
                   "scratch", "scratches", "waterproof", "stopped working", "died", "dead", "quality"],
    "connectivity": ["signal", "reception", "wifi", "wi-fi", "bluetooth", "network", "sim",
                     "4g", "lte", "gps", "data", "coverage"],
    "seller_service": ["shipping", "seller", "delivery", "delivered", "packaging", "warranty",
                       "customer service", "arrived", "refund", "returned", "return", "support"],
}

PATTERNS = {
    aspect: re.compile(
        r"\b(" + "|".join(sorted((re.escape(t) for t in terms), key=len, reverse=True)) + r")\b",
        re.IGNORECASE,
    )
    for aspect, terms in ASPECTS.items()
}


def find_aspects(sentence: str):
    """Return list of (aspect, matched_term) found in a sentence."""
    found = []
    for aspect, pat in PATTERNS.items():
        m = pat.search(sentence)
        if m:
            found.append((aspect, m.group(1).lower()))
    return found


def discover_terms(unmatched_sentences, limit=8000):
    """Use spaCy noun chunks to find frequent candidate aspect terms we missed."""
    nlp = spacy.load("en_core_web_sm", disable=["ner", "lemmatizer"])
    skip = {"i", "it", "you", "he", "she", "they", "we", "this", "that", "one", "thing",
            "phone", "item", "product", "something", "everything", "nothing", "lot", "bit",
            "time", "day", "days", "month", "months", "year", "years", "problem", "problems"}
    counter = Counter()
    for doc in nlp.pipe(unmatched_sentences[:limit], batch_size=256):
        for chunk in doc.noun_chunks:
            root = chunk.root.text.lower()
            if root.isalpha() and len(root) > 2 and root not in skip and not chunk.root.is_stop:
                counter[root] += 1
    return counter


def main():
    sents = pd.read_parquet(PROC / "sentences.parquet")
    print("Sentences:", len(sents))

    rows = []
    unmatched = []
    for rid, sid, text in zip(sents["review_id"], sents["sent_id"], sents["sentence"]):
        found = find_aspects(text)
        if not found:
            unmatched.append(text)
        for aspect, term in found:
            rows.append((rid, sid, text, aspect, term))

    out = pd.DataFrame(rows, columns=["review_id", "sent_id", "sentence", "aspect", "term"])
    out.to_parquet(PROC / "aspect_sentences.parquet", index=False)

    covered = out[["review_id", "sent_id"]].drop_duplicates().shape[0]
    print(f"\nSentences with at least one aspect: {covered} ({covered / len(sents):.1%})")
    print(f"Total (sentence, aspect) pairs: {len(out)}")
    print("\nPairs per aspect:")
    print(out["aspect"].value_counts())
    print("\nTop matched terms:")
    print(out["term"].value_counts().head(20))

    print("\nDiscovering extra candidate terms with spaCy (about 1-2 minutes)...")
    counter = discover_terms(unmatched)
    disc = pd.DataFrame(counter.most_common(60), columns=["term", "count"])
    disc.to_csv(PROC / "discovered_terms.csv", index=False)
    print("Most frequent nouns not covered by the lexicon:")
    print(disc.head(30).to_string(index=False))


if __name__ == "__main__":
    main()