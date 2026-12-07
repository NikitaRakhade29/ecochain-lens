"""
Generates a SYNTHETIC dataset: 5,000 suppliers and 200,000 shipments.

Outputs (in this folder):
  suppliers_5k.csv    supplier master data
  shipments_200k.csv  shipment rows with REPORTED CO2
  supplier_labels.csv ground truth, used ONLY by evaluate.py (never loaded into the warehouse)

Supplier behaviour (decided per supplier, not per shipment):
  - 5 %  "under_reporter"  report 20-70 % less CO2 than DEFRA says they should
  - 8 %  "sloppy_honest"   systematically 10-20 % off (about half over-report): NOT fraud, a hard negative
  - 87 % "clean"           report within about +/-4 % of the expected value
"""
import csv
import os
import random
import time
from pathlib import Path

from factors import FACTORS, MODES

BASE = Path(__file__).resolve().parent
COUNTRIES = ["India", "China", "Germany", "USA", "Vietnam", "Japan", "Brazil", "South Korea"]
SECTORS = ["Steel", "Chemicals", "Electronics", "Textiles", "Automotive", "Pharmaceuticals"]

# Realistic (weight t, distance km) ranges per mode
RANGES = {
    "TRUCK": ((2, 40), (50, 2000)),
    "RAIL": ((20, 400), (200, 4000)),
    "SEA": ((50, 1500), (1500, 9500)),
    "AIR": ((0.5, 25), (500, 9500)),
}


def generate(suppliers_count=5000, shipments_count=200_000, output_dir=BASE, seed=42):
    random.seed(seed)
    output_dir = Path(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    start = time.time()
    print(f"Generating {suppliers_count:,} suppliers and {shipments_count:,} shipments ...")

    ids = [f"SUP-{1000 + i}" for i in range(1, suppliers_count + 1)]
    shuffled = ids[:]
    random.shuffle(shuffled)

    n_fraud = int(suppliers_count * 0.05)
    n_sloppy = int(suppliers_count * 0.08)
    bias, scenario = {}, {}

    for sid in shuffled[:n_fraud]:
        bias[sid], scenario[sid] = random.uniform(0.30, 0.80), "under_reporter"
    for sid in shuffled[n_fraud : n_fraud + n_sloppy]:
        bias[sid] = random.choice([random.uniform(0.80, 0.90), random.uniform(1.10, 1.20)])
        scenario[sid] = "sloppy_honest"
    for sid in shuffled[n_fraud + n_sloppy :]:
        bias[sid], scenario[sid] = 1.0, "clean"

    with open(output_dir / "suppliers_5k.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["SUPPLIER_ID", "SUPPLIER_NAME", "COUNTRY", "INDUSTRY", "TIER"])
        for i, sid in enumerate(ids, start=1):
            w.writerow([sid, f"Vendor_{i}", random.choice(COUNTRIES), random.choice(SECTORS), random.choice([1, 2, 3])])

    with open(output_dir / "supplier_labels.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["SUPPLIER_ID", "IS_ANOMALY", "SCENARIO"])
        for sid in ids:
            w.writerow([sid, int(scenario[sid] == "under_reporter"), scenario[sid]])

    with open(output_dir / "shipments_200k.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["SHIPMENT_ID", "SUPPLIER_ID", "TRANSPORT_MODE", "WEIGHT_TONS", "DISTANCE_KM", "REPORTED_CO2_TONS"])
        for n in range(1, shipments_count + 1):
            sid = random.choice(ids)
            mode = random.choice(MODES)
            (w_lo, w_hi), (d_lo, d_hi) = RANGES[mode]
            weight = round(random.uniform(w_lo, w_hi), 2)
            dist = round(random.uniform(d_lo, d_hi), 2)
            expected = weight * dist * FACTORS[mode]
            reported = expected * bias[sid] * random.uniform(0.96, 1.04)
            w.writerow([f"SHP-{n:07d}", sid, mode, weight, dist, round(reported, 4)])
            if n % 50_000 == 0:
                print(f"   ... {n:,} / {shipments_count:,}")

    print(f"Done in {time.time() - start:.1f}s  ({n_fraud} under-reporters, {n_sloppy} sloppy-honest suppliers)")


if __name__ == "__main__":
    generate()