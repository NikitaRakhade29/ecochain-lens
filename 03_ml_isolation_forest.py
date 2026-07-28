import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
import duckdb
import os
import snowflake.connector

def run_ml_pipeline():
    print("🤖 Executing Machine Learning Anomaly Detection (Isolation Forest)...")

    # Check if DuckDB database exists (offline mode) or Snowflake
    use_duckdb = os.path.exists("ecochain.db")

    if use_duckdb:
        print("🦆 Connecting to local DuckDB for ML feature extraction...")
        conn = duckdb.connect("ecochain.db")
        df = conn.execute("SELECT * FROM SUPPLIER_ANALYTICS").fetchdf()
    else:
        account = os.getenv("SNOWFLAKE_ACCOUNT", "")
        user = os.getenv("SNOWFLAKE_USER", "")
        password = os.getenv("SNOWFLAKE_PASSWORD", "")
        
        if not account:
            print("❌ No Snowflake credentials or local DuckDB database found. Please run 01_generate_dataset.py & 02_duckdb_fallback.py first.")
            return False
            
        conn = snowflake.connector.connect(
            user=user, password=password, account=account,
            database="ECOCHAIN_DB", schema="SCOPE3", warehouse="COMPUTE_WH"
        )
        cursor = conn.cursor()
        df = cursor.execute("SELECT * FROM SUPPLIER_ANALYTICS").fetch_pandas_all()

    print(f"📊 Extracted {len(df):,} supplier records. Computing feature engineering matrix...")

    # Feature 1: Discrepancy Percentage
    df["CO2_DISCREPANCY_PCT"] = (
        (df["TOTAL_EXPECTED_CO2"] - df["TOTAL_REPORTED_CO2"]) / df["TOTAL_EXPECTED_CO2"].replace(0, 1)
    ) * 100

    features = df[["TOTAL_WEIGHT_TONS", "TOTAL_DISTANCE_KM", "AIR_RATIO", "CO2_DISCREPANCY_PCT"]].fillna(0)

    # Train Isolation Forest Model (5% contamination rate for greenwashing fraud)
    model = IsolationForest(n_estimators=100, contamination=0.05, random_state=42)
    df["ANOMALY_SCORE"] = model.fit_predict(features)
    df["RISK_LEVEL"] = df["ANOMALY_SCORE"].apply(lambda x: "HIGH_RISK_SUSPICIOUS" if x == -1 else "NORMAL")

    flagged_count = len(df[df["RISK_LEVEL"] == "HIGH_RISK_SUSPICIOUS"])
    print(f"🚨 Isolation Forest ML Flagged {flagged_count:,} High-Risk Greenwashing Suppliers!")

    # Write Risk Scores back to Database
    risk_df = df[["SUPPLIER_ID", "CO2_DISCREPANCY_PCT", "RISK_LEVEL"]]

    if use_duckdb:
        conn.execute("CREATE OR REPLACE TABLE SUPPLIER_RISK_SCORES AS SELECT * FROM risk_df")
        conn.close()
        print("✅ Saved ML Risk Scores to DuckDB table SUPPLIER_RISK_SCORES!")
    else:
        cursor.execute("CREATE OR REPLACE TABLE SUPPLIER_RISK_SCORES (SUPPLIER_ID VARCHAR(50), CO2_DISCREPANCY_PCT FLOAT, RISK_LEVEL VARCHAR(50))")
        risk_tuples = risk_df.to_records(index=False).tolist()
        cursor.executemany("INSERT INTO SUPPLIER_RISK_SCORES VALUES (%s, %s, %s)", risk_tuples)
        conn.close()
        print("✅ Saved ML Risk Scores to Snowflake table SUPPLIER_RISK_SCORES!")

    return True

if __name__ == "__main__":
    run_ml_pipeline()
