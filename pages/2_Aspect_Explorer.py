import plotly.express as px
import streamlit as st
from wordcloud import STOPWORDS, WordCloud

from utils import COLORS, load_data

st.set_page_config(page_title="Aspect Explorer", layout="wide")
df, _ = load_data()
st.title("🔍 Aspect Explorer")

aspect = st.selectbox("Aspect", sorted(df.aspect.unique()))
d = df[df.aspect == aspect]

c1, c2, c3 = st.columns(3)
c1.metric("Mentions", f"{len(d):,}")
c2.metric("Positive", f"{(d.absa_label == 'positive').mean():.0%}")
c3.metric("Negative", f"{(d.absa_label == 'negative').mean():.0%}")


def cloud(texts, cmap):
    text = " ".join(texts[:2000])
    if not text.strip():
        return None
    wc = WordCloud(width=700, height=350, background_color="white", colormap=cmap,
                   stopwords=STOPWORDS | {"phone", "one", "s", "t", "u"}).generate(text)
    return wc.to_array()


a, b = st.columns(2)
a.subheader("Positive mentions")
img = cloud(d[d.absa_label == "positive"].sentence.tolist(), "Greens")
if img is not None:
    a.image(img)
b.subheader("Negative mentions")
img = cloud(d[d.absa_label == "negative"].sentence.tolist(), "Reds")
if img is not None:
    b.image(img)

terms = d.groupby("term").agg(mentions=("term", "size"), sentiment=("absa_score", "mean"))
terms = terms.sort_values("mentions", ascending=False).head(12).reset_index()
fig = px.bar(terms, x="term", y="mentions", color="sentiment", color_continuous_scale="RdYlGn",
             range_color=(-1, 1), title="Most frequent trigger terms (colour = mean sentiment)")
st.plotly_chart(fig, use_container_width=True)

st.subheader("Example sentences")
col1, col2 = st.columns(2)
cols = ["sentence", "term", "absa_score"]
col1.write("Most positive")
col1.dataframe(d.nlargest(8, "absa_score")[cols], hide_index=True)
col2.write("Most negative")
col2.dataframe(d.nsmallest(8, "absa_score")[cols], hide_index=True)