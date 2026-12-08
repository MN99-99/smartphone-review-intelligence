from pathlib import Path

import pandas as pd
import streamlit as st

PROC = Path("data/processed")
COLORS = {"positive": "#2e9e5b", "neutral": "#9aa0a6", "negative": "#d64545"}
SEGMENTS = ["Budget (<$100)", "Mid ($100-300)", "Premium (>$300)"]


@st.cache_data
def load_data():
    s = pd.read_parquet(PROC / "aspect_sentiments.parquet")
    r = pd.read_parquet(PROC / "reviews_clean.parquet")
    df = s.merge(r[["review_id", "product", "brand", "price", "rating"]], on="review_id")
    df["segment"] = pd.cut(df["price"], [-1, 100, 300, 1e9], labels=SEGMENTS)
    df["aspect"] = df["aspect"].str.replace("_", " ")
    return df, r


def eligible_brands(df, min_pairs=150):
    counts = df[df.brand != "Unknown"].groupby("brand").size()
    return counts[counts >= min_pairs].sort_values(ascending=False).index.tolist()