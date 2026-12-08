import plotly.express as px
import streamlit as st

from utils import SEGMENTS, load_data

st.set_page_config(page_title="Price Segments", layout="wide")
df, _ = load_data()
st.title("💰 Price Segment Analysis")

d = df.dropna(subset=["segment"])
st.caption(f"{d.review_id.nunique():,} reviews have price information.")

piv = d.pivot_table(index="segment", columns="aspect", values="absa_score",
                    aggfunc="mean", observed=True).reindex(SEGMENTS)
fig = px.imshow(piv, color_continuous_scale="RdYlGn", zmin=-1, zmax=1, text_auto=".2f",
                aspect="auto", title="Mean aspect sentiment by price segment")
st.plotly_chart(fig, use_container_width=True)

aspect = st.selectbox("Compare one aspect across segments", sorted(d.aspect.unique()))
mix = d[d.aspect == aspect].groupby(["segment", "absa_label"], observed=True).size().unstack(fill_value=0)
mix = mix.div(mix.sum(axis=1), axis=0).reindex(SEGMENTS)
fig = px.bar(mix, barmode="stack", title=f"Sentiment mix for '{aspect}'",
             color_discrete_map={"positive": "#2e9e5b", "neutral": "#9aa0a6", "negative": "#d64545"})
st.plotly_chart(fig, use_container_width=True)

st.dataframe(d.groupby("segment", observed=True).agg(
    reviews=("review_id", "nunique"), avg_price=("price", "mean"),
    avg_rating=("rating", "mean"), avg_sentiment=("absa_score", "mean")).round(2))