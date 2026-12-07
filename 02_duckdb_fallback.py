"""Local, offline pipeline: loads the CSVs into DuckDB and builds SUPPLIER_ANALYTICS."""
from pathlib import Path
import duckdb
from sql_templates import analytics_sql

BASE = Path(__file__).resolve().parent
DB_PATH = BASE / "ecochain.db"


def run_duckdb_pipeline() -> bool:
    sup_csv = BASE / "suppliers_5k.csv"
    ship_csv = BASE / "shipments_200k.csv"

    if not (sup_csv.exists() and ship_csv.exists()):
        print("CSV files not found. Run 01_generate_dataset.py first.")
        return False

    print("Running local DuckDB pipeline ...")
    conn = duckdb.connect(str(DB_PATH))

    # Escape single quotes in file paths so SQL never breaks
    sup_path = sup_csv.as_posix().replace("'", "''")
    ship_path = ship_csv.as_posix().replace("'", "''")

    conn.execute(f"CREATE OR REPLACE TABLE SUPPLIERS AS SELECT * FROM read_csv_auto('{sup_path}')")
    conn.execute(f"CREATE OR REPLACE TABLE SHIPMENTS AS SELECT * FROM read_csv_auto('{ship_path}')")
    conn.execute(analytics_sql("SHIPMENTS", "SUPPLIERS", "DOUBLE"))

    n_ship = conn.execute("SELECT COUNT(*) FROM SHIPMENTS").fetchone()[0]
    n_sup, ship_in_analytics, expected, reported, unmapped = conn.execute(
        "SELECT COUNT(*), SUM(TOTAL_SHIPMENTS), SUM(TOTAL_EXPECTED_CO2), SUM(TOTAL_REPORTED_CO2), "
        "SUM(UNMAPPED_MODE_SHIPMENTS) FROM SUPPLIER_ANALYTICS"
    ).fetchone()

    print(f"  suppliers: {n_sup:,} | shipments loaded: {n_ship:,} | shipments in analytics: {int(ship_in_analytics):,}")
    print(f"  expected CO2: {expected:,.1f} t | reported CO2: {reported:,.1f} t | unmapped-mode shipments: {int(unmapped)}")

    if int(ship_in_analytics) != n_ship:
        print("  WARNING: some shipments were lost in the join - check SUPPLIER_ID values.")

    conn.close()
    return True


if __name__ == "__main__":
    run_duckdb_pipeline()