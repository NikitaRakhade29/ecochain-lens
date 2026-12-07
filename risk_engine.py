"""Core scoring logic: validates uploaded shipments, aggregates per supplier, and runs Isolation Forest."""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from factors import FACTORS, MODES

REQUIRED_COLUMNS = [
    "SUPPLIER_ID",
    "TRANSPORT_MODE",
    "WEIGHT_TONS",
    "DISTANCE_KM",
    "REPORTED_CO2_TONS",
]

TOLERANCE_PCT = 10.0
SCORE_PER_PCT = 3
MEDIUM_SCORE = 30
HIGH_SCORE = 60


class UploadError(Exception):
    """Raised when an uploaded CSV/Excel file is missing required columns or valid data."""


def score_suppliers(df: pd.DataFrame) -> pd.DataFrame:
    """Calculates CO2 gap %, runs Isolation Forest, and assigns RISK_SCORE (0-100) and RISK_LEVEL."""
    out = df.copy()
    if out.empty:
        return out

    # Gap %: positive means the supplier reported LESS CO2 than expected
    expected = out["TOTAL_EXPECTED_CO2"].replace(0, np.nan)
    out["CO2_DISCREPANCY_PCT"] = ((out["TOTAL_EXPECTED_CO2"] - out["TOTAL_REPORTED_CO2"]) / expected * 100.0).fillna(0.0)

    # Isolation Forest anomaly detection
    if len(out) >= 10:
        features = out[["TOTAL_WEIGHT_TONS", "TOTAL_DISTANCE_KM", "AIR_RATIO", "CO2_DISCREPANCY_PCT"]].fillna(0.0)
        model = IsolationForest(n_estimators=200, contamination=0.05, random_state=42)
        preds = model.fit_predict(features)
        out["ML_FLAG"] = (preds == -1).astype(int)
    else:
        out["ML_FLAG"] = 0

    # Risk score = 3 * gap% + 15 (if ML flagged and gap >= 5%), capped at 100
    def calc_score(row):
        gap = max(0.0, float(row["CO2_DISCREPANCY_PCT"]))
        ml_bonus = 15 if (int(row["ML_FLAG"]) == 1 and gap >= 5.0) else 0
        return min(100, int(round(gap * SCORE_PER_PCT + ml_bonus)))

    out["RISK_SCORE"] = out.apply(calc_score, axis=1)
    out["RISK_LEVEL"] = out["RISK_SCORE"].apply(
        lambda s: "HIGH" if s >= HIGH_SCORE else ("MEDIUM" if s >= MEDIUM_SCORE else "LOW")
    )
    return out


def process_shipments(raw: pd.DataFrame) -> pd.DataFrame:
    """Validates raw shipment rows, calculates expected CO2, aggregates by supplier, and scores them."""
    df = raw.copy()
    df.columns = [str(c).upper().strip() for c in df.columns]

    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise UploadError(f"Missing required column(s): {', '.join(missing)}")

    if df.empty:
        raise UploadError("The file has no shipment rows.")

    # Fill optional descriptive columns if not provided
    if "SUPPLIER_NAME" not in df.columns:
        df["SUPPLIER_NAME"] = df["SUPPLIER_ID"].astype(str)
    if "COUNTRY" not in df.columns:
        df["COUNTRY"] = "Unknown"
    if "INDUSTRY" not in df.columns:
        df["INDUSTRY"] = "Unknown"

    # Convert numeric columns safely
    for col in ["WEIGHT_TONS", "DISTANCE_KM", "REPORTED_CO2_TONS"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if df[["WEIGHT_TONS", "DISTANCE_KM", "REPORTED_CO2_TONS"]].isna().any().any():
        raise UploadError("WEIGHT_TONS, DISTANCE_KM, and REPORTED_CO2_TONS must contain valid numbers.")

    df["MODE_CLEAN"] = df["TRANSPORT_MODE"].astype(str).str.upper().str.strip()
    df["FACTOR"] = df["MODE_CLEAN"].map(FACTORS)
    df["TONNE_KM"] = df["WEIGHT_TONS"] * df["DISTANCE_KM"]
    df["EXPECTED_CO2"] = (df["TONNE_KM"] * df["FACTOR"]).fillna(0.0)
    df["IS_AIR"] = (df["MODE_CLEAN"] == "AIR").astype(int)
    df["IS_UNMAPPED"] = df["FACTOR"].isna().astype(int)

    for m in MODES:
        df[f"EXP_CO2_{m}"] = np.where(df["MODE_CLEAN"] == m, df["EXPECTED_CO2"], 0.0)

    agg = (
        df.groupby("SUPPLIER_ID", as_index=False)
        .agg(
            SUPPLIER_NAME=("SUPPLIER_NAME", "first"),
            COUNTRY=("COUNTRY", "first"),
            INDUSTRY=("INDUSTRY", "first"),
            TOTAL_SHIPMENTS=("WEIGHT_TONS", "count"),
            TOTAL_WEIGHT_TONS=("WEIGHT_TONS", "sum"),
            TOTAL_DISTANCE_KM=("DISTANCE_KM", "sum"),
            TOTAL_TONNE_KM=("TONNE_KM", "sum"),
            TOTAL_REPORTED_CO2=("REPORTED_CO2_TONS", "sum"),
            TOTAL_EXPECTED_CO2=("EXPECTED_CO2", "sum"),
            AIR_SHIPMENTS=("IS_AIR", "sum"),
            EXP_CO2_AIR=("EXP_CO2_AIR", "sum"),
            EXP_CO2_TRUCK=("EXP_CO2_TRUCK", "sum"),
            EXP_CO2_RAIL=("EXP_CO2_RAIL", "sum"),
            EXP_CO2_SEA=("EXP_CO2_SEA", "sum"),
            UNMAPPED_MODE_SHIPMENTS=("IS_UNMAPPED", "sum"),
        )
    )
    agg["AIR_RATIO"] = (agg["AIR_SHIPMENTS"] / agg["TOTAL_SHIPMENTS"]).round(4)
    agg = agg.drop(columns=["AIR_SHIPMENTS"])

    return score_suppliers(agg)