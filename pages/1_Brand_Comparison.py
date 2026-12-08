import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils import eligible_brands, load_data

st.set_page_config(page_title="Brand Comparison", layout="wide")
df, _ = load_data()
st.title("🏷️ Brand Comparison")

brands = eligible_brands(df)
sel = st.multiselect("Choose brands", brands, default=brands[:4])
if not sel:
    st.stop()

piv = df[df.brand.isin(sel)].pivot_table(index="brand", columns="aspect",
                                         values="absa_score", aggfunc="mean")
fig = go.Figure()
for b in piv.index:
    vals = piv.loc[b].fillna(0).tolist()
    theta = list(piv.columns)
    fig.add_trace(go.Scatterpolar(r=vals + vals[:1], theta=theta + theta[:1], fill="toself", name=b))
fig.update_layout(polar=dict(radialaxis=dict(range=[-1, 1])), height=550,
                  title="Aspect sentiment profile (radar)")
st.plotly_chart(fig, use_container_width=True)

fig = px.imshow(piv, color_continuous_scale="RdYlGn", zmin=-1, zmax=1, text_auto=".2f",
                aspect="auto", title="Mean aspect sentiment heatmap")
st.plotly_chart(fig, use_container_width=True)

st.caption("Brands with fewer than 150 aspect mentions and the 'Unknown' brand are excluded.")