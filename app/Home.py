import sys
from pathlib import Path
import json
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
from src.database import run_query

st.set_page_config(page_title="Gurgaon Real Estate Intelligence", page_icon="🏠", layout="wide")

st.title("🏠 Gurgaon Real Estate Price Predictor, Analytics & Recommender")
st.markdown(
    "End-to-end machine learning web application built on scraped **99acres** Gurgaon residential listings, "
    "backed by **XGBoost**, **SHAP**, **SQLite**, and a **multi-factor recommender system**."
)

meta = json.loads((ROOT / "models/model_metadata.json").read_text())
stats = run_query("SELECT COUNT(*) AS n, ROUND(AVG(price_cr), 2) AS avg_p, COUNT(DISTINCT sector) AS sectors FROM properties")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Clean Listings", f"{int(stats['n'][0]):,}")
c2.metric("Unique Sectors", f"{int(stats['sectors'][0])}")
c3.metric("Best Model", meta["best_model"])
c4.metric("Test R² / MAE", f"{meta['test_r2_cr']:.2f} / ±₹{meta['test_mae_cr']:.2f} Cr")

st.divider()
st.subheader("10-Model Benchmark Summary")
bench = pd.read_csv(ROOT / "models/model_benchmark.csv")
st.dataframe(bench, width="stretch", hide_index=True)

st.info("Use the sidebar on the left to navigate between **Price Predictor**, **Analytics**, and **Recommender**.")