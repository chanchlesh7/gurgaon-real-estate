import sys
from pathlib import Path
import matplotlib.pyplot as plt
import plotly.express as px
import streamlit as st
from wordcloud import WordCloud

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))
from src.database import run_query

st.set_page_config(page_title="Market Analytics", page_icon="📊", layout="wide")
st.title("📊 Gurgaon Real Estate Market Analytics")

# 1. Geo Map (SQL aggregation by sector)
st.subheader("1. Sector-Level Price per Sq.Ft. Geo Map")
sector_df = run_query("""
    SELECT sector,
           ROUND(AVG(price_per_sqft), 0) AS avg_price_per_sqft,
           ROUND(AVG(area_sqft), 0) AS avg_area_sqft,
           ROUND(AVG(price_cr), 2) AS avg_price_cr,
           AVG(latitude_clean) AS lat,
           AVG(longitude_clean) AS lon,
           COUNT(*) AS listings
    FROM properties
    GROUP BY sector
    HAVING listings >= 3
""")

fig_map = px.scatter_map(
    sector_df,
    lat="lat",
    lon="lon",
    color="avg_price_per_sqft",
    size="avg_area_sqft",
    hover_name="sector",
    hover_data=["avg_price_cr", "listings"],
    color_continuous_scale="Viridis",
    map_style="carto-positron",
    height=520,
)
st.plotly_chart(fig_map, width="stretch")

# 2. Scatter & Box Plots
df = run_query("SELECT sector, price_cr, area_sqft, bedrooms, luxury_score, description FROM properties")

c1, c2 = st.columns(2)
with c1:
    st.subheader("2. Area vs. Price")
    fig_scatter = px.scatter(
        df, x="area_sqft", y="price_cr", color="bedrooms",
        hover_data=["sector"], labels={"area_sqft": "Area (sq.ft.)", "price_cr": "Price (Cr)"}
    )
    st.plotly_chart(fig_scatter, width="stretch")

with c2:
    st.subheader("3. Price Distribution by BHK")
    fig_box = px.box(
        df, x="bedrooms", y="price_cr",
        labels={"bedrooms": "Bedrooms (BHK)", "price_cr": "Price (Cr)"}
    )
    st.plotly_chart(fig_box, width="stretch")

# 3. Sector Word Cloud
st.subheader("4. Amenities & Description Word Cloud")
selected_sector = st.selectbox("Filter by Sector", ["All"] + sorted(df["sector"].unique().tolist()))
text_series = df["description"] if selected_sector == "All" else df[df["sector"] == selected_sector]["description"]
text = " ".join(text_series.dropna().astype(str))

if text.strip():
    wc = WordCloud(width=900, height=350, background_color="white", max_words=100).generate(text)
    fig_wc, ax = plt.subplots(figsize=(10, 4))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    st.pyplot(fig_wc)