import os
import snowflake.connector


def run_snowflake_pipeline():
    account = os.getenv("SNOWFLAKE_ACCOUNT", "YOUR_ACCOUNT_IDENTIFIER")
    user = os.getenv("SNOWFLAKE_USER", "YOUR_USERNAME")
    password = os.getenv("SNOWFLAKE_PASSWORD", "YOUR_PASSWORD")

    if account == "YOUR_ACCOUNT_IDENTIFIER" or not account:
        print("Snowflake credentials not set in environment variables (SNOWFLAKE_ACCOUNT, SNOWFLAKE_USER, SNOWFLAKE_PASSWORD).")
        print("Set credentials in your environment or run 02_duckdb_fallback.py for 100% offline local testing.")
        return False

    print("Connecting to Snowflake Cloud Data Warehouse...")
    try:
        conn = snowflake.connector.connect(
            user=user,
            password=password,
            account=account,
            database="ECOCHAIN_DB",
            schema="SCOPE3",
            warehouse="COMPUTE_WH",
        )
        cursor = conn.cursor()

        print("Uploading CSVs to Snowflake Stage @CSV_STAGE...")
        cursor.execute("PUT file://suppliers_5k.csv @CSV_STAGE OVERWRITE=TRUE")
        cursor.execute("PUT file://shipments_200k.csv @CSV_STAGE OVERWRITE=TRUE")

        print("Copying data into Snowflake tables...")
        cursor.execute("TRUNCATE TABLE IF EXISTS SUPPLIERS")
        cursor.execute("TRUNCATE TABLE IF EXISTS SHIPMENTS")
        cursor.execute("COPY INTO SUPPLIERS FROM @CSV_STAGE/suppliers_5k.csv FILE_FORMAT=(TYPE='CSV' SKIP_HEADER=1)")
        cursor.execute("COPY INTO SHIPMENTS FROM @CSV_STAGE/shipments_200k.csv FILE_FORMAT=(TYPE='CSV' SKIP_HEADER=1)")

        print("Computing Scope 3 CO2 Emissions using Snowflake SQL in-database transformation...")
        sql_compute = """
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

            -- In-Database Expected CO2 Formula via UK DESNZ / DEFRA 2026 Factors (tCO2e / tonne-km)
            ROUND(SUM(s.WEIGHT_TONS * s.DISTANCE_KM * (
                CASE
                    WHEN UPPER(s.TRANSPORT_MODE) = 'AIR'   THEN 0.00089939
                    WHEN UPPER(s.TRANSPORT_MODE) = 'TRUCK' THEN 0.00010356
                    WHEN UPPER(s.TRANSPORT_MODE) = 'RAIL'  THEN 0.00002583
                    WHEN UPPER(s.TRANSPORT_MODE) = 'SEA'   THEN 0.00001612
                    ELSE 0.00010356
                END
            )), 2) AS TOTAL_EXPECTED_CO2,

            -- Feature for ML Anomaly Detection
            ROUND(
                CAST(SUM(CASE WHEN UPPER(s.TRANSPORT_MODE) = 'AIR' THEN 1 ELSE 0 END) AS FLOAT)
                / NULLIF(COUNT(s.SHIPMENT_ID), 0),
                4
            ) AS AIR_RATIO

        FROM SHIPMENTS s
        JOIN SUPPLIERS sup ON s.SUPPLIER_ID = sup.SUPPLIER_ID
        GROUP BY s.SUPPLIER_ID, sup.SUPPLIER_NAME, sup.COUNTRY, sup.INDUSTRY;
        """
        cursor.execute(sql_compute)
        print("SUPPLIER_ANALYTICS table computed in Snowflake!")
        conn.close()
        return True
    except Exception as e:
        print(f"Snowflake connection error: {e}")
        return False


if __name__ == "__main__":
    run_snowflake_pipeline()
