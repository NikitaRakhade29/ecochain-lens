"""
Builds validation_test_dataset.csv (100 rows, 10 labelled anomalies) and evaluates
the app's upload-path risk logic against the labels.

Usage:  python make_validation_dataset.py
Output: validation_test_dataset.csv  (+ metrics printed to the console)
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

# MUST match the factors used in 01_generate_dataset.py / 02_duckdb_fallback.py / app.py
# (tCO2e per tonne-km = DESNZ/DEFRA kg CO2e per tonne-km / 1000). Verify against the official file.
FACTORS = {"AIR": 0.00089939, "TRUCK": 0.00010356, "RAIL": 0.00002583, "SEA": 0.00001612}

# Realistic weight (t) and distance (km) ranges per mode
RANGES = {
    "TRUCK": ((5, 40),   (100, 1800)),
    "RAIL":  ((40, 400), (300, 3500)),
    "SEA":   ((100, 1500), (2000, 9500)),
    "AIR":   ((1, 25),   (800, 9000)),
}
COUNTRIES = ["India", "China", "Germany", "USA", "Vietnam", "Japan", "Brazil", "South Korea"]
INDUSTRIES = ["Steel", "Chemicals", "Electronics", "Textiles", "Automotive", "Pharmaceuticals"]
N, N_ANOM = 100, 10


def build(seed=7):
    rng = np.random.default_rng(seed)
    modes = np.array(["TRUCK", "RAIL", "SEA", "AIR"] * (N // 4))
    rng.shuffle(modes)
    anom_idx = set(rng.choice(N, N_ANOM, replace=False).tolist())

    rows = []
    for i in range(N):
        m = modes[i]
        (w_lo, w_hi), (d_lo, d_hi) = RANGES[m]
        w = round(float(rng.uniform(w_lo, w_hi)), 2)
        d = round(float(rng.uniform(d_lo, d_hi)), 1)
        expected = w * d * FACTORS[m]
        if i in anom_idx:                       # under-reports by 20-65 %
            reported = expected * rng.uniform(0.35, 0.80)
        else:                                   # honest: +/- 10 % reporting noise
            reported = expected * rng.uniform(0.90, 1.10)
        rows.append({
            "SUPPLIER_ID": f"SUP-{1001 + i}",
            "SUPPLIER_NAME": f"Vendor_{1001 + i}",
            "COUNTRY": str(rng.choice(COUNTRIES)),
            "INDUSTRY": str(rng.choice(INDUSTRIES)),
            "TRANSPORT_MODE": m,
            "WEIGHT_TONS": w,
            "DISTANCE_KM": d,
            "REPORTED_CO2_TONS": round(float(reported), 4),
            "IS_ANOMALY": int(i in anom_idx),
        })
    return pd.DataFrame(rows)


def evaluate(df):
    """Same logic as process_uploaded_file() in app.py (10% contamination, 200 trees)."""
    exp = df.WEIGHT_TONS * df.DISTANCE_KM * df.TRANSPORT_MODE.map(FACTORS)
    disc = (exp - df.REPORTED_CO2_TONS) / exp.replace(0, 1) * 100
    feats = pd.DataFrame({
        "TOTAL_SHIPMENTS": 1, "TOTAL_WEIGHT_TONS": df.WEIGHT_TONS, "TOTAL_DISTANCE_KM": df.DISTANCE_KM,
        "TOTAL_EXPECTED_CO2": exp, "TOTAL_REPORTED_CO2": df.REPORTED_CO2_TONS, "CO2_DISCREPANCY_PCT": disc,
    }).fillna(0)
    flag = IsolationForest(n_estimators=200, contamination=0.10, random_state=42).fit_predict(feats)
    high = ((flag == -1) & (disc >= 20)) | (disc >= 40)
    truth = df.IS_ANOMALY.astype(bool)
    tp, fp, fn = int((truth & high).sum()), int((~truth & high).sum()), int((truth & ~high).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return dict(TP=tp, FP=fp, FN=fn, precision=round(p, 3), recall=round(r, 3), f1=round(f1, 3)), disc


if __name__ == "__main__":
    data = build()
    data.to_csv("validation_test_dataset.csv", index=False)
    metrics, disc = evaluate(data)
    print("Rows:", len(data), "| anomalies:", int(data.IS_ANOMALY.sum()))
    print("Metrics:", metrics)
