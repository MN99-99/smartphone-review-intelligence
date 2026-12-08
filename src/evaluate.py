import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix, f1_score)

PROC = Path("data/processed")
ASSETS = Path("assets")
LABELS = ["negative", "neutral", "positive"]
ALIASES = {"neg": "negative", "neu": "neutral", "pos": "positive"}


def vader_label(x):
    return "positive" if x >= 0.05 else "negative" if x <= -0.05 else "neutral"


# ---------- Part A: automatic evaluation against star ratings ----------
def part_a():
    ASSETS.mkdir(exist_ok=True)
    s = pd.read_parquet(PROC / "aspect_sentiments.parquet")
    r = pd.read_parquet(PROC / "reviews_clean.parquet")[["review_id", "rating"]]
    s = s.merge(r, on="review_id")

    rev = s.groupby("review_id").agg(
        absa=("absa_score", "mean"), vader=("vader", "mean"), rating=("rating", "first")
    ).reset_index()

    out = {"reviews_evaluated": int(len(rev)), "aspect_pairs": int(len(s))}
    out["spearman_absa_vs_rating"] = round(float(spearmanr(rev.absa, rev.rating)[0]), 3)
    out["spearman_vader_vs_rating"] = round(float(spearmanr(rev.vader, rev.rating)[0]), 3)

    pol = rev[rev.rating != 3]
    truth = np.where(pol.rating >= 4, "positive", "negative")
    out["polarity_accuracy_absa"] = round(float(accuracy_score(
        truth, np.where(pol.absa > 0, "positive", "negative"))), 3)
    out["polarity_accuracy_vader"] = round(float(accuracy_score(
        truth, np.where(pol.vader > 0, "positive", "negative"))), 3)

    rows = []
    for a, g in s.groupby("aspect"):
        rows.append((a, len(g),
                     float(spearmanr(g.absa_score, g.rating)[0]),
                     float(spearmanr(g.vader, g.rating)[0])))
    asp = pd.DataFrame(rows, columns=["aspect", "pairs", "absa_corr", "vader_corr"]).round(3)
    asp = asp.sort_values("absa_corr", ascending=False)
    asp.to_csv(PROC / "aspect_correlation.csv", index=False)

    x = np.arange(len(asp))
    plt.figure(figsize=(10, 5))
    plt.bar(x - 0.2, asp.absa_corr, 0.4, label="DeBERTa ABSA")
    plt.bar(x + 0.2, asp.vader_corr, 0.4, label="VADER")
    plt.xticks(x, asp.aspect, rotation=40, ha="right")
    plt.ylabel("Spearman correlation with star rating")
    plt.title("Aspect sentiment vs star rating")
    plt.legend()
    plt.tight_layout()
    plt.savefig(ASSETS / "aspect_correlation.png", dpi=150)
    plt.close()

    json.dump(out, open(PROC / "metrics_auto.json", "w"), indent=2)
    print("\n=== Automatic evaluation (against star ratings) ===")
    print(json.dumps(out, indent=2))
    print("\nPer-aspect correlation:\n", asp.to_string(index=False))
    print("\nSaved assets/aspect_correlation.png")


# ---------- Part B: hand-labelled gold sample ----------
def make_sample(n):
    s = pd.read_parquet(PROC / "aspect_sentiments.parquet").reset_index(drop=True)
    s["row_id"] = s.index
    per = max(1, n // s["aspect"].nunique())
    parts = [g.sample(min(per, len(g)), random_state=7) for _, g in s.groupby("aspect")]
    samp = pd.concat(parts).sample(frac=1, random_state=7)
    samp = samp[["row_id", "aspect", "term", "sentence"]].copy()
    samp["gold_label"] = ""
    samp.to_csv(PROC / "gold_sample.csv", index=False, encoding="utf-8-sig")
    print(f"Wrote {len(samp)} rows to data/processed/gold_sample.csv")
    print("Fill the gold_label column with: negative / neutral / positive")


def score_gold():
    ASSETS.mkdir(exist_ok=True)
    g = pd.read_csv(PROC / "gold_sample.csv", encoding="utf-8-sig")
    g["gold_label"] = g["gold_label"].astype(str).str.strip().str.lower().replace(ALIASES)
    g = g[g["gold_label"].isin(LABELS)]
    if g.empty:
        raise SystemExit("No valid labels found in gold_label column.")

    s = pd.read_parquet(PROC / "aspect_sentiments.parquet").reset_index(drop=True)
    s["row_id"] = s.index
    g = g.merge(s[["row_id", "absa_label", "vader"]], on="row_id")
    g["vader_label"] = g["vader"].apply(vader_label)

    res = {"labelled_pairs": int(len(g))}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, (name, col) in zip(axes, [("DeBERTa ABSA", "absa_label"), ("VADER", "vader_label")]):
        acc = accuracy_score(g.gold_label, g[col])
        f1 = f1_score(g.gold_label, g[col], average="macro", labels=LABELS)
        res[name] = {"accuracy": round(float(acc), 3), "macro_f1": round(float(f1), 3)}
        print(f"\n=== {name} ===")
        print(classification_report(g.gold_label, g[col], labels=LABELS, zero_division=0))
        cm = confusion_matrix(g.gold_label, g[col], labels=LABELS)
        ConfusionMatrixDisplay(cm, display_labels=LABELS).plot(ax=ax, colorbar=False)
        ax.set_title(name)
    plt.tight_layout()
    plt.savefig(ASSETS / "confusion_matrices.png", dpi=150)
    plt.close()

    json.dump(res, open(PROC / "metrics_gold.json", "w"), indent=2)
    print("\nSummary:", json.dumps(res, indent=2))
    print("Saved assets/confusion_matrices.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--make-sample", type=int, default=0)
    ap.add_argument("--score-gold", action="store_true")
    a = ap.parse_args()
    if a.make_sample:
        make_sample(a.make_sample)
    elif a.score_gold:
        score_gold()
    else:
        part_a()