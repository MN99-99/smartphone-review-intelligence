import re
from pathlib import Path

import pandas as pd
import spacy

RAW = Path("data/raw/Amazon_Unlocked_Mobile.csv")
OUT_DIR = Path("data/processed")
SAMPLE_SIZE = 10000
SEED = 42
MIN_CHARS, MAX_CHARS = 30, 1500


def clean_text(text: str) -> str:
    text = str(text)
    text = re.sub(r"<[^>]+>", " ", text)      # HTML tags
    text = re.sub(r"http\S+", " ", text)      # URLs
    text = re.sub(r"\s+", " ", text).strip()  # extra whitespace
    return text


def mostly_english(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return False
    return sum(c.isascii() for c in letters) / len(letters) > 0.95


def strip_non_ascii(text: str) -> str:
    return text.encode("ascii", "ignore").decode().strip()


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading raw data...")
    df = pd.read_csv(RAW)
    print("Raw shape:", df.shape)

    df = df.rename(columns={
        "Product Name": "product",
        "Brand Name": "brand",
        "Price": "price",
        "Rating": "rating",
        "Reviews": "review",
        "Review Votes": "votes",
    })

    df = df.dropna(subset=["review", "rating"])
    df["brand"] = df["brand"].fillna("Unknown").astype(str).str.strip().str.title()
    df["product"] = df["product"].fillna("Unknown").astype(str)
    df["votes"] = df["votes"].fillna(0)

    df["review"] = df["review"].apply(clean_text)
    df = df.drop_duplicates(subset=["review"])
    df = df[df["review"].str.len().between(MIN_CHARS, MAX_CHARS)]
    df = df[df["review"].apply(mostly_english)]
    df["review"] = df["review"].apply(strip_non_ascii)
    print("After cleaning:", df.shape)

    n = min(SAMPLE_SIZE, len(df))
    df = df.sample(n=n, random_state=SEED).reset_index(drop=True)
    df.insert(0, "review_id", df.index)
    df["rating"] = df["rating"].astype(int)
    print("Sampled:", df.shape)

    print("Splitting into sentences...")
    nlp = spacy.blank("en")
    nlp.add_pipe("sentencizer")
    rows = []
    for rid, doc in zip(df["review_id"], nlp.pipe(df["review"], batch_size=500)):
        for i, sent in enumerate(doc.sents):
            s = sent.text.strip()
            if len(s) >= 15:
                rows.append((rid, i, s))
    sents = pd.DataFrame(rows, columns=["review_id", "sent_id", "sentence"])

    df.to_parquet(OUT_DIR / "reviews_clean.parquet", index=False)
    sents.to_parquet(OUT_DIR / "sentences.parquet", index=False)

    print(f"Saved {len(df)} reviews and {len(sents)} sentences to {OUT_DIR}")
    print(df["rating"].value_counts().sort_index())
    print(df["brand"].value_counts().head(10))


if __name__ == "__main__":
    main()