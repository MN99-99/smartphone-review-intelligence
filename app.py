import plotly.express as px
import streamlit as st

from utils import COLORS, load_data

st.set_page_config(page_title="Smartphone Review Intelligence", page_icon="📱", layout="wide")
df, reviews = load_data()

st.title("📱 Smartphone Review Intelligence")
st.caption("Aspect-Based Sentiment Analysis of Amazon smartphone reviews (DeBERTa-v3 ABSA)")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Reviews analysed", f"{reviews.shape[0]:,}")
c2.metric("Aspect mentions", f"{len(df):,}")
c3.metric("Brands", f"{df.brand.nunique():,}")
c4.metric("Average rating", f"{reviews.rating.mean():.2f} ★")

left, right = st.columns(2)

net = df.groupby("aspect").absa_score.mean().sort_values()
fig = px.bar(net, orientation="h", color=net.values, color_continuous_scale="RdYlGn",
             range_color=(-1, 1), labels={"value": "Mean sentiment (-1 to +1)", "aspect": ""},
             title="Net sentiment by aspect")
fig.update_layout(coloraxis_showscale=False, showlegend=False)
left.plotly_chart(fig, use_container_width=True)

mix = df.groupby(["aspect", "absa_label"]).size().unstack(fill_value=0)
mix = mix.div(mix.sum(axis=1), axis=0).loc[net.index]
fig = px.bar(mix, orientation="h", color_discrete_map=COLORS,
             labels={"value": "Share of mentions", "aspect": ""}, title="Sentiment mix by aspect")
fig.update_layout(legend_title="")
right.plotly_chart(fig, use_container_width=True)

rating = reviews.rating.value_counts().sort_index()
fig = px.bar(rating, labels={"index": "Star rating", "value": "Reviews"}, title="Rating distribution")
fig.update_layout(showlegend=False)
st.plotly_chart(fig, use_container_width=True)

st.info("Use the sidebar to explore brands, aspects, price segments and individual reviews, "
        "or try the Live Analyzer on your own text.")