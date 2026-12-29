import pandas as pd
import numpy as np
from pathlib import Path

RAW_PATH = Path("data/raw/gurgaon_properties_cleaned.csv")
PROCESSED_DIR = Path("data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def run_cleaning():
    df = pd.read_csv(RAW_PATH)
    print(f"Raw shape: {df.shape}")



    # 1. Save PROJECT listings separately
    projects_df = df[df["type"] == "PROJECT"].copy()
    projects_df.to_csv(PROCESSED_DIR / "gurgaon_projects.csv", index=False)




    # 2. Keep only individual PROPERTY listings & drop invalid/duplicate rows
    prop_df = df[df["type"] == "PROPERTY"].copy()
    prop_df = prop_df.drop_duplicates(subset=["id"])
    prop_df = prop_df[
        ~prop_df["invalid_price"]
        & ~prop_df["invalid_area"]
        & ~prop_df["invalid_coordinates"]
        & ~prop_df["invalid_bathrooms"]
    ].copy()
    print(f"After filtering PROPERTY & invalid flags: {prop_df.shape}")





    # 3. Standardize target price (Crores) and sector
    prop_df["price_cr"] = (prop_df["price.min"] / 1e7).round(4)
    prop_df["sector"] = (
        prop_df["locality"]
        .astype(str)
        .str.replace(", Gurgaon", "", regex=False)
        .str.strip()
    )





    # 4. Impute missing area.sqft by (sector, bedrooms), fallback to bedrooms
    prop_df["area_sqft"] = prop_df["area.sqft"].fillna(
        prop_df.groupby(["sector", "bedrooms"])["area.sqft"].transform("median")
    )
    prop_df["area_sqft"] = prop_df["area_sqft"].fillna(
        prop_df.groupby("bedrooms")["area.sqft"].transform("median")
    )
    prop_df = prop_df.dropna(subset=["price_cr", "area_sqft", "bedrooms", "bathrooms"])


    # Recalculate price_per_sqft
    prop_df["price_per_sqft"] = (prop_df["price.min"] / prop_df["area_sqft"]).round(2)





    # 5. Remove IQR outliers on price_per_sqft + basic area sanity check
    q1, q3 = prop_df["price_per_sqft"].quantile([0.25, 0.75])
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr

    prop_df = prop_df[
        (prop_df["price_per_sqft"] >= lower) & (prop_df["price_per_sqft"] <= upper)
    ]
    prop_df = prop_df[(prop_df["area_sqft"] / prop_df["bedrooms"]) >= 200]


    

    # 6. Save Phase 1 output
    out_path = PROCESSED_DIR / "gurgaon_properties_phase1.csv"
    prop_df.to_csv(out_path, index=False)

    print(f"Final Phase 1 shape: {prop_df.shape}")
    print("\nSummary statistics:")
    print(
        prop_df[["price_cr", "area_sqft", "price_per_sqft", "bedrooms", "bathrooms"]]
        .describe()
        .round(2)
    )
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    run_cleaning()