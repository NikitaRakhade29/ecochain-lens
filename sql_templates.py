"""Shared SQL query to build SUPPLIER_ANALYTICS in both DuckDB and Snowflake."""
from factors import FACTORS, sql_mode_factor_case


def analytics_sql(
    shipments_table: str = "SHIPMENTS",
    suppliers_table: str = "SUPPLIERS",
    float_type: str = "DOUBLE",
) -> str:
    factor_case = sql_mode_factor_case("s.TRANSPORT_MODE")
    return f"""
    CREATE OR REPLACE TABLE SUPPLIER_ANALYTICS AS
    SELECT
        s.SUPPLIER_ID,
        sup.SUPPLIER_NAME,
        sup.COUNTRY,
        sup.INDUSTRY,
        COUNT(s.SHIPMENT_ID) AS TOTAL_SHIPMENTS,
        ROUND(SUM(s.WEIGHT_TONS), 2) AS TOTAL_WEIGHT_TONS,
        ROUND(SUM(s.DISTANCE_KM), 2) AS TOTAL_DISTANCE_KM,
        ROUND(SUM(s.WEIGHT_TONS * s.DISTANCE_KM), 2) AS TOTAL_TONNE_KM,
        ROUND(SUM(s.REPORTED_CO2_TONS), 2) AS TOTAL_REPORTED_CO2,
        ROUND(SUM(COALESCE(s.WEIGHT_TONS * s.DISTANCE_KM * ({factor_case}), 0)), 2) AS TOTAL_EXPECTED_CO2,
        ROUND(
            CAST(SUM(CASE WHEN UPPER(TRIM(s.TRANSPORT_MODE)) = 'AIR' THEN 1 ELSE 0 END) AS {float_type})
            / NULLIF(COUNT(s.SHIPMENT_ID), 0),
            4
        ) AS AIR_RATIO,
        ROUND(SUM(CASE WHEN UPPER(TRIM(s.TRANSPORT_MODE)) = 'AIR'   THEN s.WEIGHT_TONS * s.DISTANCE_KM * {FACTORS['AIR']:.10f}   ELSE 0 END), 2) AS EXP_CO2_AIR,
        ROUND(SUM(CASE WHEN UPPER(TRIM(s.TRANSPORT_MODE)) = 'TRUCK' THEN s.WEIGHT_TONS * s.DISTANCE_KM * {FACTORS['TRUCK']:.10f} ELSE 0 END), 2) AS EXP_CO2_TRUCK,
        ROUND(SUM(CASE WHEN UPPER(TRIM(s.TRANSPORT_MODE)) = 'RAIL'  THEN s.WEIGHT_TONS * s.DISTANCE_KM * {FACTORS['RAIL']:.10f}  ELSE 0 END), 2) AS EXP_CO2_RAIL,
        ROUND(SUM(CASE WHEN UPPER(TRIM(s.TRANSPORT_MODE)) = 'SEA'   THEN s.WEIGHT_TONS * s.DISTANCE_KM * {FACTORS['SEA']:.10f}   ELSE 0 END), 2) AS EXP_CO2_SEA,
        SUM(CASE WHEN ({factor_case}) IS NULL THEN 1 ELSE 0 END) AS UNMAPPED_MODE_SHIPMENTS
    FROM {shipments_table} s
    JOIN {suppliers_table} sup ON s.SUPPLIER_ID = sup.SUPPLIER_ID
    GROUP BY s.SUPPLIER_ID, sup.SUPPLIER_NAME, sup.COUNTRY, sup.INDUSTRY;
    """