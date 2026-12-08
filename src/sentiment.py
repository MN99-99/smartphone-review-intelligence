import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

PROC = Path("data/processed")
CHUNK_DIR = PROC / "chunks"
MODEL_NAME = "yangheng/deberta-v3-base-absa-v1.1"
BATCH_SIZE = 32
CHUNK_ROWS = 1000
MAX_LEN = 128


def load_model():
    print("Loading model (first run downloads ~700 MB)...")
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
    model.eval()
    id2label = {int(k): v.lower() for k, v in model.config.id2label.items()}
    print("Model labels:", id2label)
    return tok, model, id2label


def score_pairs(tok, model, id2label, sentences, terms):
    """Return an (N, 3) array of probabilities ordered [neg, neu, pos]."""
    order = np.argsort([len(s) for s in sentences])  # sort by length -> faster batches
    probs = np.zeros((len(sentences), 3), dtype=np.float32)
    idx = {v: k for k, v in id2label.items()}
    cols = [idx["negative"], idx["neutral"], idx["positive"]]

    with torch.inference_mode():
        for start in range(0, len(order), BATCH_SIZE):
            batch_idx = order[start:start + BATCH_SIZE]
            enc = tok(
                [sentences[i] for i in batch_idx],
                [terms[i] for i in batch_idx],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=MAX_LEN,
            )
            logits = model(**enc).logits
            p = torch.softmax(logits, dim=-1).numpy()[:, cols]
            probs[batch_idx] = p
    return probs


def process_chunk(chunk, tok, model, id2label, vader):
    sentences = chunk["sentence"].tolist()
    terms = chunk["term"].tolist()
    probs = score_pairs(tok, model, id2label, sentences, terms)

    out = chunk.copy()
    out["p_neg"], out["p_neu"], out["p_pos"] = probs[:, 0], probs[:, 1], probs[:, 2]
    labels = np.array(["negative", "neutral", "positive"])
    out["absa_label"] = labels[probs.argmax(axis=1)]
    out["absa_score"] = probs[:, 2] - probs[:, 0]  # range -1 .. +1
    out["vader"] = [vader.polarity_scores(s)["compound"] for s in sentences]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="quick speed test on N rows, saves nothing")
    args = ap.parse_args()

    torch.set_num_threads(max(1, torch.get_num_threads()))
    df = pd.read_parquet(PROC / "aspect_sentences.parquet").reset_index(drop=True)
    print("Pairs to score:", len(df))

    tok, model, id2label = load_model()
    vader = SentimentIntensityAnalyzer()

    if args.limit:
        sample = df.sample(args.limit, random_state=1).reset_index(drop=True)
        t0 = time.time()
        res = process_chunk(sample, tok, model, id2label, vader)
        dt = time.time() - t0
        rate = args.limit / dt
        print(f"\nScored {args.limit} pairs in {dt:.1f}s ({rate:.1f} pairs/s)")
        print(f"Estimated time for all {len(df)} pairs: {len(df) / rate / 60:.1f} minutes")
        print(res[["sentence", "term", "absa_label", "absa_score", "vader"]].head(10).to_string())
        return

    CHUNK_DIR.mkdir(parents=True, exist_ok=True)
    n_chunks = (len(df) + CHUNK_ROWS - 1) // CHUNK_ROWS
    t0 = time.time()
    for c in range(n_chunks):
        path = CHUNK_DIR / f"chunk_{c:04d}.parquet"
        if path.exists():
            continue  # resume support
        chunk = df.iloc[c * CHUNK_ROWS:(c + 1) * CHUNK_ROWS].reset_index(drop=True)
        process_chunk(chunk, tok, model, id2label, vader).to_parquet(path, index=False)
        elapsed = (time.time() - t0) / 60
        print(f"Chunk {c + 1}/{n_chunks} done  |  elapsed {elapsed:.1f} min")

    final = pd.concat(
        [pd.read_parquet(CHUNK_DIR / f"chunk_{c:04d}.parquet") for c in range(n_chunks)],
        ignore_index=True,
    )
    final.to_parquet(PROC / "aspect_sentiments.parquet", index=False)
    print("\nSaved", len(final), "rows to data/processed/aspect_sentiments.parquet")
    print(final["absa_label"].value_counts(normalize=True).round(3))


if __name__ == "__main__":
    main()