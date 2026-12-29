from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path("data/processed/gurgaon_properties_phase2.csv")
OUT_PATH = Path("models/recommender_artifacts.joblib")


def haversine_matrix(lats, lons):
    """Compute pairwise distance in km between all projects."""
    R = 6371.0
    lat_rad = np.radians(lats)[:, None]
    lon_rad = np.radians(lons)[:, None]

    dlat = lat_rad - lat_rad.T
    dlon = lon_rad - lon_rad.T

    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat_rad) * np.cos(lat_rad.T) * np.sin(dlon / 2.0) ** 2
    c = 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    return R * c


def build_recommender():
    df = pd.read_csv(DATA_PATH)

    # Aggregate to society/project level
    projects = (
        df.groupby("project", as_index=False)
        .agg(
            sector=("sector", lambda s: s.mode().iloc[0]),
            avg_price_cr=("price_cr", "median"),
            avg_price_per_sqft=("price_per_sqft", "median"),
            avg_area_sqft=("area_sqft", "median"),
            avg_luxury=("luxury_score", "mean"),
            latitude=("latitude_clean", "median"),
            longitude=("longitude_clean", "median"),
            listings_count=("id", "count"),
            combined_desc=("description", lambda s: " ".join(s.dropna().astype(str))),
        )
        .reset_index(drop=True)
    )

    # 1. Facilities / Description similarity (TF-IDF + Cosine)
    tfidf = TfidfVectorizer(stop_words="english", max_features=1000)
    tfidf_mat = tfidf.fit_transform(projects["combined_desc"])
    sim_facilities = cosine_similarity(tfidf_mat)

    # 2. Price & Size similarity
    price_feats = StandardScaler().fit_transform(
        projects[["avg_price_cr", "avg_price_per_sqft", "avg_area_sqft", "avg_luxury"]]
    )
    sim_price = cosine_similarity(price_feats)

    # 3. Location similarity (Haversine distance -> 0 to 1 similarity)
    dist_km = haversine_matrix(projects["latitude"].values, projects["longitude"].values)
    sim_location = 1.0 / (1.0 + dist_km)

    artifacts = {
        "projects": projects.drop(columns=["combined_desc"]),
        "sim_facilities": sim_facilities,
        "sim_price": sim_price,
        "sim_location": sim_location,
        "dist_km": dist_km,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifacts, OUT_PATH)
    print(f"Saved recommender artifacts for {len(projects)} unique projects -> {OUT_PATH}")

    # Quick sanity test
    sample_project = projects.iloc[0]["project"]
    print(f"\nSample recommendations for '{sample_project}':")
    print(recommend_projects(sample_project, top_n=5, artifacts=artifacts).to_string(index=False))


def recommend_projects(
    project_name: str,
    top_n: int = 5,
    w_location: float = 0.4,
    w_price: float = 0.35,
    w_facilities: float = 0.25,
    artifacts=None,
):
    if artifacts is None:
        artifacts = joblib.load(OUT_PATH)

    projects = artifacts["projects"]
    idx_list = projects.index[projects["project"] == project_name].tolist()
    if not idx_list:
        return pd.DataFrame()

    idx = idx_list[0]
    combined_score = (
        w_location * artifacts["sim_location"][idx]
        + w_price * artifacts["sim_price"][idx]
        + w_facilities * artifacts["sim_facilities"][idx]
    )

    scores = list(enumerate(combined_score))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)
    top_indices = [i for i, _ in scores if i != idx][:top_n]

    recs = projects.iloc[top_indices].copy()
    recs["similarity_score"] = [round(combined_score[i], 3) for i in top_indices]
    recs["distance_km"] = [round(artifacts["dist_km"][idx, i], 2) for i in top_indices]
    return recs[["project", "sector", "avg_price_cr", "avg_area_sqft", "distance_km", "similarity_score"]]


if __name__ == "__main__":
    build_recommender()