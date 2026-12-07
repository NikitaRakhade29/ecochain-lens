"""
Measures how well the scoring engine finds the planted under-reporters.

  python evaluate.py --validation   100-row labelled file (validation_test_dataset.csv)
  python evaluate.py --warehouse    200k synthetic dataset (needs steps 01, 02, 03 first)
  python evaluate.py --validation --warehouse --json metrics.json

"Alert" = RISK_LEVEL is HIGH.  Truth = IS_ANOMALY from the label column / supplier_labels.csv.
These are SYNTHETIC datasets: the numbers show the code works as designed, not real-world accuracy.
"""
import argparse
import json
from pathlib import Path

import duckdb
import pandas as pd

from risk_engine import process_shipments

BASE = Path(__file__).resolve().parent


def metrics(truth: pd.Series, alert: pd.Series) -> dict:
    truth, alert = truth.astype(bool), alert.astype(bool)
    tp = int((truth & alert).sum())
    fp = int((~truth & alert).sum())
    fn = int((truth & ~alert).sum())
    tn = int((~truth & ~alert).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn, "precision": round(p, 3), "recall": round(r, 3), "f1": round(f1, 3)}


def evaluate_validation(path: Path = BASE / "validation_test_dataset.csv") -> dict:
    raw = pd.read_csv(path)
    if "IS_ANOMALY" not in raw.columns:
        raise SystemExit("validation file has no IS_ANOMALY column - run make_validation_dataset.py")
    scored = process_shipments(raw)
    labels = raw.groupby("SUPPLIER_ID")["IS_ANOMALY"].max()
    scored = scored.join(labels, on="SUPPLIER_ID")
    out = metrics(scored["IS_ANOMALY"], scored["RISK_LEVEL"] == "HIGH")
    out["rows"] = len(scored)
    out["_wrong"] = scored[(scored["IS_ANOMALY"].astype(bool)) != (scored["RISK_LEVEL"] == "HIGH")][
        ["SUPPLIER_ID", "IS_ANOMALY", "CO2_DISCREPANCY_PCT", "ML_FLAG", "RISK_SCORE", "RISK_LEVEL"]
    ]
    return out


def evaluate_warehouse() -> dict:
    db, labels_csv = BASE / "ecochain.db", BASE / "supplier_labels.csv"
    if not (db.exists() and labels_csv.exists()):
        raise SystemExit("Run 01_generate_dataset.py, 02_duckdb_fallback.py and 03_ml_isolation_forest.py first.")
    conn = duckdb.connect(str(db), read_only=True)
    scored = conn.execute(
        "SELECT SUPPLIER_ID, CO2_DISCREPANCY_PCT, ML_FLAG, RISK_SCORE, RISK_LEVEL FROM SUPPLIER_RISK_SCORES"
    ).fetchdf()
    conn.close()
    scored = scored.merge(pd.read_csv(labels_csv), on="SUPPLIER_ID", how="left")
    out = metrics(scored["IS_ANOMALY"], scored["RISK_LEVEL"] == "HIGH")
    out["rows"] = len(scored)
    out["by_scenario"] = scored.groupby("SCENARIO")["RISK_LEVEL"].value_counts().unstack(fill_value=0).to_dict("index")
    out["_wrong"] = scored[(scored["IS_ANOMALY"].astype(bool)) != (scored["RISK_LEVEL"] == "HIGH")].head(15)
    return out


def show(title: str, res: dict) -> dict:
    wrong = res.pop("_wrong")
    print(f"\n=== {title} ({res['rows']} suppliers) ===")
    print(f"  Precision {res['precision']:.1%} | Recall {res['recall']:.1%} | F1 {res['f1']:.1%}")
    print(f"  TP {res['TP']}  FP {res['FP']}  FN {res['FN']}  TN {res['TN']}")
    if "by_scenario" in res:
        print("  Risk level by scenario:", res["by_scenario"])
    if len(wrong):
        print("  Mistakes (first rows):")
        print(wrong.round(1).to_string(index=False))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--validation", action="store_true")
    ap.add_argument("--warehouse", action="store_true")
    ap.add_argument("--json", help="write the metrics to this file")
    args = ap.parse_args()
    if not (args.validation or args.warehouse):
        args.validation = True
    results = {}
    if args.validation:
        results["validation"] = show("Validation set", evaluate_validation())
    if args.warehouse:
        results["warehouse"] = show("Warehouse dataset", evaluate_warehouse())
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=2, default=str))