import sys
from pathlib import Path
import joblib
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))
from src.recommender import recommend_projects

st.set_page_config(page_title="Society Recommender", page_icon="🧭", layout="wide")
st.title("🧭 Society & Property Recommender")

@st.cache_resource
def load_rec_artifacts():
    return joblib.load(ROOT / "models/recommender_artifacts.joblib")

artifacts = load_rec_artifacts()
projects_list = sorted(artifacts["projects"]["project"].tolist())

selected_project = st.selectbox("Select a Society / Project", projects_list)

c1, c2, c3, c4 = st.columns(4)
w_loc = c1.slider("Location Weight", 0.0, 1.0, 0.40, 0.05)
w_price = c2.slider("Price & Size Weight", 0.0, 1.0, 0.35, 0.05)
w_fac = c3.slider("Facilities Weight", 0.0, 1.0, 0.25, 0.05)
top_n = c4.slider("Number of Recommendations", 3, 10, 5)

if st.button("Find Similar Societies", type="primary"):
    recs = recommend_projects(
        selected_project,
        top_n=top_n,
        w_location=w_loc,
        w_price=w_price,
        w_facilities=w_fac,
        artifacts=artifacts,
    )
    st.subheader(f"Top {top_n} Societies Similar to **{selected_project}**")
    st.dataframe(recs, width="stretch", hide_index=True)