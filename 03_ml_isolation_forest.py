"""Scores every supplier (risk_engine.score_suppliers) and writes SUPPLIER_RISK_SCORES back to the warehouse."""
import argparse
import os
from pathlib import Path
import duckdb
from risk_engine import score_suppliers

BASE = Path(__file__).resolve().parent
DB_PATH = BASE / "ecochain.db"
RISK_COLS = ["SUPPLIER_ID", "CO2_DISCREPANCY_PCT", "ML_FLAG", "RISK_SCORE", "RISK_LEVEL"]


def clean_snowflake_account(account: str) -> str:
    return account.replace("https://", "").replace("http://", "").split(".snowflakecomputing.com")[0].strip("/")


def run_ml_pipeline(engine: str | None = None) -> bool:
    engine = engine or ("duckdb" if DB_PATH.exists() else "snowflake")
    print(f"Scoring suppliers (engine: {engine}) ...")

    if engine == "duckdb":
        if not DB_PATH.exists():
            print("ecochain.db not found. Run 01_generate_dataset.py and 02_duckdb_fallback.py first.")
            return False
        conn = duckdb.connect(str(DB_PATH))
        df = conn.execute("SELECT * FROM SUPPLIER_ANALYTICS").fetchdf()
    else:
        import snowflake.connector
        from snowflake.connector.pandas_tools import write_pandas

        account = os.getenv("SNOWFLAKE_ACCOUNT", "")
        if not account:
            print("No Snowflake credentials found. Use --engine duckdb after running 02_duckdb_fallback.py.")
            return False

        conn = snowflake.connector.connect(
            user=os.getenv("SNOWFLAKE_USER", ""),
            password=os.getenv("SNOWFLAKE_PASSWORD", ""),
            account=clean_snowflake_account(account),
            database="ECOCHAIN_DB",
            schema="SCOPE3",
            warehouse="COMPUTE_WH",
        )
        df = conn.cursor().execute("SELECT * FROM SUPPLIER_ANALYTICS").fetch_pandas_all()

    scored = score_suppliers(df)
    risk_df = scored[RISK_COLS]
    counts = scored["RISK_LEVEL"].value_counts().to_dict()
    print(
        f"Scored {len(scored):,} suppliers -> "
        f"HIGH {counts.get('HIGH', 0):,} | MEDIUM {counts.get('MEDIUM', 0):,} | LOW {counts.get('LOW', 0):,}"
    )

    if engine == "duckdb":
        conn.register("risk_df", risk_df)
        conn.execute("CREATE OR REPLACE TABLE SUPPLIER_RISK_SCORES AS SELECT * FROM risk_df")
    else:
        write_pandas(conn, risk_df, "SUPPLIER_RISK_SCORES", auto_create_table=True, overwrite=True)

    conn.close()
    print("Saved SUPPLIER_RISK_SCORES.")
    return True


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["duckdb", "snowflake"], help="default: duckdb if ecochain.db exists")
    run_ml_pipeline(ap.parse_args().engine)