import sqlite3
from pathlib import Path
import pandas as pd

DATA_PATH = Path("data/processed/gurgaon_properties_phase2.csv")
DB_PATH = Path("data/real_estate.db")


def init_db():
    df = pd.read_csv(DATA_PATH)
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(DB_PATH) as conn:
        # 1. Load properties table
        df.to_sql("properties", conn, if_exists="replace", index=False)

        # 2. Create prediction_logs table for Streamlit app
        conn.execute("""
            CREATE TABLE IF NOT EXISTS prediction_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                sector TEXT,
                area_sqft REAL,
                bedrooms INTEGER,
                bathrooms INTEGER,
                area_type TEXT,
                luxury_score INTEGER,
                predicted_price_cr REAL
            )
        """)
        conn.commit()

    print(f"SQLite database initialized at {DB_PATH} ({len(df)} rows in 'properties').")


def run_query(query: str, params=()):
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql_query(query, conn, params=params)


def log_prediction(sector, area_sqft, bedrooms, bathrooms, area_type, luxury_score, predicted_price_cr):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO prediction_logs
            (sector, area_sqft, bedrooms, bathrooms, area_type, luxury_score, predicted_price_cr)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (sector, area_sqft, bedrooms, bathrooms, area_type, luxury_score, predicted_price_cr),
        )
        conn.commit()


if __name__ == "__main__":
    init_db()