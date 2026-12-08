import re

import pandas as pd
import plotly.express as px
import streamlit as st

from src.aspects import find_aspects
from src.sentiment import load_model, score_pairs

st.set_page_config(page_title="Live Analyzer", layout="wide")
st.title("⚡ Live Review Analyzer")


@st.cache_resource
def get_model():
    return load_model()


text = st.text_area("Paste a smartphone review", height=150, value=(
    "The camera is amazing and the screen is gorgeous. But the battery barely lasts half a day "
    "and the charger stopped working after a week. Shipping was fast, though."))

if st.button("Analyze", type="primary") and text.strip():
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip()) > 3]
    pairs = [(s, a, t) for s in sents for a, t in find_aspects(s)]
    if not pairs:
        st.warning("No known aspects were found in this text.")
        st.stop()

    tok, model, id2label = get_model()
    probs = score_pairs(tok, model, id2label, [p[0] for p in pairs], [p[2] for p in pairs])
    labels = ["negative", "neutral", "positive"]
    res = pd.DataFrame({
        "aspect": [p[1].replace("_", " ") for p in pairs],
        "term": [p[2] for p in pairs],
        "sentiment": [labels[i] for i in probs.argmax(axis=1)],
        "score": (probs[:, 2] - probs[:, 0]).round(3),
        "sentence": [p[0] for p in pairs],
    })
    fig = px.bar(res, x="score", y="aspect", orientation="h", color="sentiment",
                 color_discrete_map={"positive": "#2e9e5b", "neutral": "#9aa0a6", "negative": "#d64545"},
                 range_x=[-1, 1], hover_data=["term", "sentence"])
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(res, hide_index=True, use_container_width=True)