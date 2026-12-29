import sys
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))
from src.database import log_prediction, run_query

st.set_page_config(page_title="Price Predictor", page_icon="💰", layout="wide")
st.title("💰 Property Price Predictor (with Live SHAP Explanation)")


@st.cache_resource
def load_assets():
    pipe = joblib.load(ROOT / "models/price_pipeline.joblib")
    meta = json.loads((ROOT / "models/model_metadata.json").read_text())
    return pipe, meta


pipe, meta = load_assets()

col1, col2, col3 = st.columns(3)
with col1:
    sector = st.selectbox("Sector / Locality", meta["sectors"])
    area_sqft = st.number_input("Area (sq.ft.)", min_value=500, max_value=10000, value=1900, step=50)
with col2:
    bedrooms = st.selectbox("Bedrooms (BHK)", [1, 2, 3, 4, 5, 6], index=2)
    bathrooms = st.selectbox("Bathrooms", [1, 2, 3, 4, 5, 6, 7, 8], index=2)
with col3:
    area_type = st.selectbox("Area Type", meta["area_types"])
    luxury_score = st.slider("Luxury Score (Amenities)", 0, 25, 8)
    is_verified = st.checkbox("Verified Listing", value=True)

if st.button("Predict Price", type="primary"):
    coords = meta["sector_coords"][sector]
    input_df = pd.DataFrame([{
        "area_sqft": float(area_sqft),
        "bedrooms": float(bedrooms),
        "bathrooms": float(bathrooms),
        "luxury_score": float(luxury_score),
        "area_per_bedroom": round(area_sqft / bedrooms, 2),
        "bath_bed_ratio": round(bathrooms / bedrooms, 2),
        "is_verified": int(is_verified),
        "latitude_clean": coords["latitude_clean"],
        "longitude_clean": coords["longitude_clean"],
        "sector_grouped": sector,
        "area_type": area_type,
    }])

    pred_cr = float(np.expm1(pipe.predict(input_df)[0]))
    mae = meta["test_mae_cr"]
    low, high = max(0.1, pred_cr - mae), pred_cr + mae

    # Log to SQLite
    log_prediction(sector, area_sqft, bedrooms, bathrooms, area_type, luxury_score, round(pred_cr, 3))

    st.success(f"### Estimated Price: **₹{pred_cr:.2f} Cr**  (Realistic Range: **₹{low:.2f} Cr – ₹{high:.2f} Cr**)")

    # Live SHAP Explanation (Native XGBoost TreeSHAP)
    st.subheader("Why this price? (Top SHAP Drivers)")
    pre = pipe.named_steps["preprocessor"]
    model = pipe.named_steps["model"]
    X_trans = pre.transform(input_df)
    feat_names = [f.replace("num__", "").replace("cat__", "") for f in pre.get_feature_names_out()]

    dmat = xgb.DMatrix(X_trans)
    shap_vals = model.get_booster().predict(dmat, pred_contribs=True)[0][:-1]

    shap_df = (
        pd.DataFrame({"Feature": feat_names, "SHAP Impact (log-price)": shap_vals})
        .assign(abs_val=lambda d: d["SHAP Impact (log-price)"].abs())
        .sort_values("abs_val", ascending=False)
        .head(8)
    )
    fig = px.bar(
        shap_df.sort_values("SHAP Impact (log-price)"),
        x="SHAP Impact (log-price)",
        y="Feature",
        orientation="h",
        color="SHAP Impact (log-price)",
        color_continuous_scale="RdBu_r",
    )
    st.plotly_chart(fig, width="stretch")

with st.expander("Recent Predictions Logged in SQLite"):
    logs = run_query(
        "SELECT timestamp, sector, area_sqft, bedrooms, predicted_price_cr "
        "FROM prediction_logs ORDER BY id DESC LIMIT 10"
    )
    st.dataframe(logs, width="stretch", hide_index=True)