import streamlit as st

from utils import eligible_brands, load_data

st.set_page_config(page_title="Review Explorer", layout="wide")
df, reviews = load_data()
st.title("📝 Review Explorer")

c1, c2, c3, c4 = st.columns(4)
brand = c1.selectbox("Brand", ["All"] + eligible_brands(df))
aspect = c2.selectbox("Aspect", ["All"] + sorted(df.aspect.unique()))
sent = c3.selectbox("Sentiment", ["All", "positive", "neutral", "negative"])
stars = c4.slider("Star rating", 1, 5, (1, 5))
q = st.text_input("Search text")

d = df[df.rating.between(*stars)]
if brand != "All":
    d = d[d.brand == brand]
if aspect != "All":
    d = d[d.aspect == aspect]
if sent != "All":
    d = d[d.absa_label == sent]
if q:
    d = d[d.sentence.str.contains(q, case=False, na=False)]

st.write(f"**{len(d):,}** matching aspect mentions")
st.dataframe(d[["review_id", "brand", "rating", "aspect", "term", "absa_label",
                "absa_score", "sentence"]].head(500), hide_index=True, use_container_width=True)

st.subheader("Read a full review")
rid = st.number_input("Review ID", min_value=0, value=int(d.review_id.iloc[0]) if len(d) else 0)
r = reviews[reviews.review_id == rid]
if len(r):
    row = r.iloc[0]
    st.write(f"**{row['product']}** | {row['brand']} | {row['rating']}★")
    st.write(row["review"])
    st.dataframe(df[df.review_id == rid][["aspect", "term", "absa_label", "absa_score", "sentence"]],
                 hide_index=True)