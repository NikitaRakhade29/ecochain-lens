import os
import sys
import snowflake.connector

def run_snowflake_pipeline():
    # 💡 Hardcode your credentials here if environment variables give password errors:
    account = os.getenv("SNOWFLAKE_ACCOUNT", "wpc93005.us-east-1")
    user = os.getenv("SNOWFLAKE_USER", "NIKITARAKHADE")
    password = os.getenv("SNOWFLAKE_PASSWORD", "NikitaRakhade29")

    # Parse app.snowflake.com/region/account URLs automatically
    if "app.snowflake.com/" in account:
        parts = account.split("app.snowflake.com/")[1].split("/")
        if len(parts) >= 2:
            region, loc = parts[0], parts[1]
            account = f"{loc}.{region}"
    else:
        account = account.replace("https://", "").replace("http://", "").split(".snowflakecomputing.com")[0].strip("/")

    if account == "YOUR_ACCOUNT_IDENTIFIER":
        print("⚠️ Snowflake credentials not set in environment variables (SNOWFLAKE_ACCOUNT, SNOWFLAKE_USER, SNOWFLAKE_PASSWORD).")
        print("💡 Please update credentials in this script or use duckdb_fallback.py for 100% offline local testing.")
        return False

    print(f"❄️ Connecting to Snowflake Cloud Data Warehouse ({account})...")
    try:
        conn = snowflake.connector.connect(
            user=user,
            password=password,
            account=account,
            database="ECOCHAIN_DB",
            schema="SCOPE3",
            warehouse="COMPUTE_WH"
        )
        cursor = conn.cursor()

        print("⬆️ Uploading CSVs to Snowflake Stage @CSV_STAGE...")
        cursor.execute("PUT file://suppliers_5k.csv @CSV_STAGE OVERWRITE=TRUE")
        cursor.execute("PUT file://shipments_200k.csv @CSV_STAGE OVERWRITE=TRUE")

        print("⚡ Copying data into Snowflake tables...")
        cursor.execute("COPY INTO SUPPLIERS FROM @CSV_STAGE/suppliers_5k.csv FILE_FORMAT=(TYPE='CSV' SKIP_HEADER=1)")
        cursor.execute("COPY INTO SHIPMENTS FROM @CSV_STAGE/shipments_200k.csv FILE_FORMAT=(TYPE='CSV' SKIP_HEADER=1)")

        print("❄️ Computing Scope 3 CO2 Emissions using Snowpark in-database transformation...")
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
            
            -- In-Database Expected CO2 Formula via DEFRA factors
            ROUND(SUM(s.WEIGHT_TONS * s.DISTANCE_KM * (
                CASE 
                    WHEN s.TRANSPORT_MODE = 'AIR' THEN 0.0005
                    WHEN s.TRANSPORT_MODE = 'TRUCK' THEN 0.000105
                    WHEN s.TRANSPORT_MODE = 'RAIL' THEN 0.0003
                    WHEN s.TRANSPORT_MODE = 'SEA' THEN 0.00012
                    ELSE 0.00005
                END
            )), 2) AS TOTAL_EXPECTED_CO2,

            -- Feature for ML Anomaly Detection
            ROUND(SUM(CASE WHEN s.TRANSPORT_MODE = 'AIR' THEN 1 ELSE 0 END) / COUNT(s.SHIPMENT_ID), 4) AS AIR_RATIO

        FROM SHIPMENTS s
        JOIN SUPPLIERS sup ON s.SUPPLIER_ID = sup.SUPPLIER_ID
        GROUP BY s.SUPPLIER_ID, sup.SUPPLIER_NAME, sup.COUNTRY, sup.INDUSTRY;
        """
        cursor.execute(sql_compute)
        print("✅ SUPPLIER_ANALYTICS table computed in Snowflake!")
        conn.close()
        return True
    except Exception as e:
        print(f"❌ Snowflake connection error: {e}")
        return False

if __name__ == "__main__":
    run_snowflake_pipeline()
