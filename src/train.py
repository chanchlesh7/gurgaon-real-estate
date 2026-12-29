import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    AdaBoostRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

DATA_PATH = Path("data/processed/gurgaon_properties_phase2.csv")
MODELS_DIR = Path("models")
MODELS_DIR.mkdir(parents=True, exist_ok=True)

NUM_FEATURES = [
    "area_sqft",
    "bedrooms",
    "bathrooms",
    "luxury_score",
    "area_per_bedroom",
    "bath_bed_ratio",
    "is_verified",
    "latitude_clean",
    "longitude_clean",
]
CAT_FEATURES = ["sector_grouped", "area_type"]


def build_preprocessor():
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUM_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_FEATURES),
        ]
    )


def get_models():
    return {
        "Linear Regression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0),
        "Lasso": Lasso(alpha=0.001, max_iter=5000),
        "SVR": SVR(C=1.0, epsilon=0.05),
        "Decision Tree": DecisionTreeRegressor(max_depth=10, random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1),
        "Extra Trees": ExtraTreesRegressor(n_estimators=300, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, random_state=42),
        "AdaBoost": AdaBoostRegressor(n_estimators=150, random_state=42),
        "XGBoost": XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
        ),
    }


def run_training():
    df = pd.read_csv(DATA_PATH)
    X = df[NUM_FEATURES + CAT_FEATURES]
    y = np.log1p(df["price_cr"])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    kfold = KFold(n_splits=10, shuffle=True, random_state=42)
    results = []
    fitted_pipelines = {}

    for name, model in get_models().items():
        pipe = Pipeline([
            ("preprocessor", build_preprocessor()),
            ("model", model),
        ])

        cv_r2 = cross_val_score(pipe, X_train, y_train, cv=kfold, scoring="r2", n_jobs=-1).mean()

        pipe.fit(X_train, y_train)
        y_pred_log = pipe.predict(X_test)

        # Inverse log transform to evaluate in actual Crores
        y_test_cr = np.expm1(y_test)
        y_pred_cr = np.expm1(y_pred_log)

        test_r2 = r2_score(y_test_cr, y_pred_cr)
        test_mae = mean_absolute_error(y_test_cr, y_pred_cr)

        results.append({
            "Model": name,
            "CV_R2_log": round(cv_r2, 4),
            "Test_R2_Cr": round(test_r2, 4),
            "Test_MAE_Cr": round(test_mae, 4),
        })
        fitted_pipelines[name] = pipe

    results_df = pd.DataFrame(results).sort_values("Test_MAE_Cr", ascending=True)
    print("\n=== 10-Model Benchmark (sorted by Test MAE in Crores) ===")
    print(results_df.to_string(index=False))

    # Select best model by lowest Test MAE
    best_row = results_df.iloc[0]
    best_name = best_row["Model"]
    best_pipe = fitted_pipelines[best_name]

    # Save best pipeline
    model_path = MODELS_DIR / "price_pipeline.joblib"
    joblib.dump(best_pipe, model_path)

    # Save metadata for Streamlit (sector coordinates + MAE for prediction range)
    sector_coords = (
        df.groupby("sector_grouped")[["latitude_clean", "longitude_clean"]]
        .median()
        .round(6)
        .to_dict(orient="index")
    )
    metadata = {
        "best_model": best_name,
        "cv_r2_log": float(best_row["CV_R2_log"]),
        "test_r2_cr": float(best_row["Test_R2_Cr"]),
        "test_mae_cr": float(best_row["Test_MAE_Cr"]),
        "num_features": NUM_FEATURES,
        "cat_features": CAT_FEATURES,
        "sectors": sorted(df["sector_grouped"].unique().tolist()),
        "area_types": sorted(df["area_type"].unique().tolist()),
        "sector_coords": sector_coords,
    }
    meta_path = MODELS_DIR / "model_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2))

    # Save benchmark table for README / Analytics page
    results_df.to_csv(MODELS_DIR / "model_benchmark.csv", index=False)

    print(f"\nBest Model: {best_name} | Test R2: {best_row['Test_R2_Cr']} | Test MAE: ₹{best_row['Test_MAE_Cr']} Cr")
    print(f"Saved pipeline -> {model_path}")
    print(f"Saved metadata -> {meta_path}")


if __name__ == "__main__":
    run_training()