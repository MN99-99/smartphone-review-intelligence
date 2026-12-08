import json
from pathlib import Path

import pandas as pd
import streamlit as st

PROC, ASSETS = Path("data/processed"), Path("assets")
st.set_page_config(page_title="Model Evaluation", layout="wide")
st.title("📊 Model Evaluation & About")

st.header("Purpose")
st.write("Customers write thousands of reviews that mix praise and complaints in a single sentence. "
         "A single star rating or overall sentiment hides this. This system extracts the **aspects** "
         "people discuss (battery, camera, screen...) and scores the sentiment toward **each aspect**, "
         "so manufacturers and buyers can see exactly what is liked or disliked.")

st.header("Pipeline")
st.markdown("""
1. **Preprocess**: clean text, remove duplicates and non-English reviews, split into sentences (spaCy).
2. **Aspect extraction**: lexicon of 12 aspect categories plus spaCy noun-chunk discovery.
3. **Aspect-level sentiment**: DeBERTa-v3 ABSA (`yangheng/deberta-v3-base-absa-v1.1`) scores each
   *(sentence, aspect term)* pair. VADER is the sentence-level baseline.
4. **Evaluation**: correlation with star ratings and accuracy on a hand-labelled sample.
5. **Dashboard**: Streamlit, 7 pages, deployed to the cloud.
""")

st.header("Automatic evaluation (vs star ratings)")
f = PROC / "metrics_auto.json"
if f.exists():
    m = json.load(open(f))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Spearman, ABSA", m["spearman_absa_vs_rating"])
    c2.metric("Spearman, VADER", m["spearman_vader_vs_rating"])
    c3.metric("Polarity acc., ABSA", f"{m['polarity_accuracy_absa']:.1%}")
    c4.metric("Polarity acc., VADER", f"{m['polarity_accuracy_vader']:.1%}")
if (ASSETS / "aspect_correlation.png").exists():
    st.image(str(ASSETS / "aspect_correlation.png"))
if (PROC / "aspect_correlation.csv").exists():
    st.dataframe(pd.read_csv(PROC / "aspect_correlation.csv"), hide_index=True)

st.header("Hand-labelled evaluation")
g = PROC / "metrics_gold.json"
if g.exists():
    st.json(json.load(open(g)))
    st.image(str(ASSETS / "confusion_matrices.png"))
else:
    st.info("Run `python src/evaluate.py --score-gold` after labelling to show results here.")

st.header("Limitations")
st.write("Keyword-based aspect extraction misses implicit aspects and some terms are ambiguous "
         "(e.g. 'light', 'fast'). Star ratings are only a proxy for aspect sentiment. "
         "The dataset has no timestamps, so no trend analysis.")