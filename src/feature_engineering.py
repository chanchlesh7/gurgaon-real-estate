import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LassoCV
from sklearn.feature_selection import RFE
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
import shap

IN_PATH = Path("data/processed/gurgaon_properties_phase1.csv")
OUT_PATH = Path("data/processed/gurgaon_properties_phase2.csv")


def extract_property_type(text):
    t = str(text).lower()
    if "villa" in t:
        return "villa"
    if "independent house" in t or "house" in t:
        return "house"
    if "builder floor" in t:
        return "builder_floor"
    return "flat"


def extract_furnishing(text):
    t = str(text).lower()
    if "unfurnished" in t:
        return "unfurnished"
    if "semi-furnished" in t or "semi furnished" in t:
        return "semi_furnished"
    if "furnished" in t:
        return "furnished"
    return "unknown"


def extract_age_of_possession(text):
    t = str(text).lower()
    if any(k in t for k in ["under construction", "new launch", "upcoming", "possession in"]):
        return "under_construction"
    if any(k in t for k in ["ready to move", "newly built", "new property", "brand new"]):
        return "ready_to_move"
    if any(k in t for k in ["resale", "old", "years old"]):
        return "resale_old"
    return "unknown"


def extract_area_type(text):
    t = str(text).lower()
    if "carpet" in t:
        return "carpet"
    if "super built" in t or "super area" in t:
        return "super_builtup"
    if "built-up" in t or "built up" in t:
        return "builtup"
    return "unknown"


LUXURY_WEIGHTS = {
    "clubhouse": 3, "club house": 3, "swimming pool": 3, "pool": 2,
    "gym": 2, "fitness": 2, "gated": 2, "security": 2, "24x7": 1,
    "power backup": 2, "park": 1, "garden": 1, "landscape": 2,
    "lift": 1, "elevator": 1, "parking": 1, "lounge": 3, "spa": 3,
    "golf": 4, "concierge": 4, "modular kitchen": 2, "air conditioned": 2
}


def compute_luxury_score(text):
    t = str(text).lower()
    return sum(weight for kw, weight in LUXURY_WEIGHTS.items() if kw in t)


def run_feature_engineering():
    df = pd.read_csv(IN_PATH)

    # 1. Engineer domain features
    df["property_type"] = df["heading"].apply(extract_property_type)
    df["furnishing"] = df["description"].apply(extract_furnishing)
    df["age_of_possession"] = df["description"].apply(extract_age_of_possession)
    df["area_type"] = (df["heading"].fillna("") + " " + df["description"].fillna("")).apply(extract_area_type)
    df["luxury_score"] = df["description"].apply(compute_luxury_score)

    # Ratio & verification features
    df["area_per_bedroom"] = (df["area_sqft"] / df["bedrooms"]).round(2)
    df["bath_bed_ratio"] = (df["bathrooms"] / df["bedrooms"]).round(2)
    df["is_verified"] = (df["verification_status"] == "Verified").astype(int)

    # Group rare sectors (< 10 listings) into "Other"
    sector_counts = df["sector"].value_counts()
    rare_sectors = sector_counts[sector_counts < 10].index
    df["sector_grouped"] = df["sector"].replace(rare_sectors, "Other")

    # 2. Save Phase 2 dataset (keep metadata columns for Analytics & Recommender)
    keep_cols = [
        "id", "project", "sector", "sector_grouped", "property_type",
        "price_cr", "price_per_sqft", "area_sqft", "bedrooms", "bathrooms",
        "furnishing", "age_of_possession", "area_type", "luxury_score",
        "area_per_bedroom", "bath_bed_ratio", "is_verified",
        "latitude_clean", "longitude_clean", "description", "url"
    ]
    df_out = df[keep_cols].copy()
    df_out.to_csv(OUT_PATH, index=False)
    print(f"Saved Phase 2 dataset: {df_out.shape} -> {OUT_PATH}\n")

    print("Feature distributions:")
    for col in ["property_type", "furnishing", "age_of_possession", "area_type"]:
        print(f"\n{col}:\n{df_out[col].value_counts()}")

    # 3. Feature Selection (Lasso, RFE, Permutation Importance, SHAP)
    num_features = [
        "area_sqft", "bedrooms", "bathrooms", "luxury_score",
        "area_per_bedroom", "bath_bed_ratio", "is_verified",
        "latitude_clean", "longitude_clean"
    ]
    cat_features = ["sector_grouped", "property_type", "furnishing", "age_of_possession", "area_type"]

    X = df_out[num_features + cat_features]
    y = np.log1p(df_out["price_cr"])  # log-transformed target

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), num_features),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_features),
    ])

    X_train_t = preprocessor.fit_transform(X_train)
    X_test_t = preprocessor.transform(X_test)
    feature_names = preprocessor.get_feature_names_out()

    # A. Lasso
    lasso = LassoCV(cv=5, random_state=42, max_iter=5000).fit(X_train_t, y_train)
    lasso_imp = np.abs(lasso.coef_)

    # B. Random Forest + RFE
    rf = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    rf.fit(X_train_t, y_train)
    rfe = RFE(estimator=RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1), n_features_to_select=15)
    rfe.fit(X_train_t, y_train)

    # C. Permutation Importance
    perm = permutation_importance(rf, X_test_t, y_test, n_repeats=10, random_state=42, n_jobs=-1)

    # D. SHAP
    explainer = shap.TreeExplainer(rf)
    shap_vals = np.abs(explainer.shap_values(X_test_t)).mean(axis=0)

    # Aggregate back to original feature names for readability
    def base_name(col):
        col = col.replace("num__", "").replace("cat__", "")
        for orig in num_features + cat_features:
            if col == orig or col.startswith(orig + "_"):
                return orig
        return col

    summary = pd.DataFrame({
        "feature": [base_name(f) for f in feature_names],
        "lasso_abs_coef": lasso_imp,
        "rfe_selected": rfe.support_.astype(int),
        "perm_importance": perm.importances_mean,
        "shap_mean_abs": shap_vals,
    }).groupby("feature", as_index=False).sum()

    summary = summary.sort_values("shap_mean_abs", ascending=False)
    print("\n=== Feature Selection Summary (sorted by SHAP) ===")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    run_feature_engineering()