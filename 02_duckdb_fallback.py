import duckdb


def run_duckdb_pipeline():
    print("Executing Local DuckDB Pipeline (Offline OLAP Engine)...")
    db_path = "ecochain.db"
    conn = duckdb.connect(db_path)

    # 1. Load CSVs
    conn.execute("CREATE OR REPLACE TABLE suppliers AS SELECT * FROM read_csv_auto('suppliers_5k.csv')")
    conn.execute("CREATE OR REPLACE TABLE shipments AS SELECT * FROM read_csv_auto('shipments_200k.csv')")

    # 2. In-Database Analytics & Aggregations (UK DESNZ / DEFRA 2026 Factors in tCO2e / tonne-km)
    sql = """
    CREATE OR REPLACE TABLE SUPPLIER_ANALYTICS AS
    SELECT
        s.SUPPLIER_ID,
        sup.SUPPLIER_NAME,
        sup.COUNTRY,
        sup.INDUSTRY,
        COUNT(s.SHIPMENT_ID) AS TOTAL_SHIPMENTS,
        ROUND(SUM(s.WEIGHT_TONS), 2) AS TOTAL_WEIGHT_TONS,
        ROUND(SUM(s.DISTANCE_KM), 2) AS TOTAL_DISTANCE_KM,
        ROUND(SUM(s.REPORTED_CO2_TONS), 2) AS TOTAL_REPORTED_CO2,

        ROUND(SUM(s.WEIGHT_TONS * s.DISTANCE_KM * (
            CASE
                WHEN UPPER(s.TRANSPORT_MODE) = 'AIR'   THEN 0.00089939
                WHEN UPPER(s.TRANSPORT_MODE) = 'TRUCK' THEN 0.00010356
                WHEN UPPER(s.TRANSPORT_MODE) = 'RAIL'  THEN 0.00002583
                WHEN UPPER(s.TRANSPORT_MODE) = 'SEA'   THEN 0.00001612
                ELSE 0.00010356
            END
        )), 2) AS TOTAL_EXPECTED_CO2,

        ROUND(
            CAST(SUM(CASE WHEN UPPER(s.TRANSPORT_MODE) = 'AIR' THEN 1 ELSE 0 END) AS DOUBLE)
            / NULLIF(COUNT(s.SHIPMENT_ID), 0),
            4
        ) AS AIR_RATIO

    FROM shipments s
    JOIN suppliers sup ON s.SUPPLIER_ID = sup.SUPPLIER_ID
    GROUP BY s.SUPPLIER_ID, sup.SUPPLIER_NAME, sup.COUNTRY, sup.INDUSTRY;
    """
    conn.execute(sql)

    cnt = conn.execute("SELECT COUNT(*) FROM SUPPLIER_ANALYTICS").fetchone()[0]
    total_co2 = conn.execute("SELECT ROUND(SUM(TOTAL_EXPECTED_CO2), 2) FROM SUPPLIER_ANALYTICS").fetchone()[0]

    print("DuckDB Local OLAP Execution Completed:")
    print(f"   - Suppliers Processed: {cnt:,}")
    print(f"   - Total Expected Scope 3 CO2: {total_co2:,.2f} Tons")

    conn.close()
    return True


if __name__ == "__main__":
    run_duckdb_pipeline()
