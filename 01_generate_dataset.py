import csv
import random
import uuid
import time
import os

# Official UK Government (DESNZ / DEFRA) 2026 GHG Conversion Factors — Freighting Goods
# Converted from kg CO2e / tonne-km to metric tonnes CO2e / tonne-km (divided by 1,000)
# - AIR:   0.89939 kg/tkm -> 0.00089939 t/tkm (International/Long-haul air freight, with RF)
# - TRUCK: 0.10356 kg/tkm -> 0.00010356 t/tkm (All HGVs, non-refrigerated, average laden)
# - RAIL:  0.02583 kg/tkm -> 0.00002583 t/tkm (Rail freight train)
# - SEA:   0.01612 kg/tkm -> 0.00001612 t/tkm (Container ship, average)
DEFRA_2026_FACTORS = {
    "AIR": 0.00089939,
    "TRUCK": 0.00010356,
    "RAIL": 0.00002583,
    "SEA": 0.00001612,
}


def generate_ecochain_data(suppliers_count=5000, shipments_count=200000, fraud_rate=0.05, output_dir="."):
    print(f"Generating EcoChain Lens Dataset: {suppliers_count:,} Suppliers & {shipments_count:,} Shipments...")
    start_time = time.time()
    random.seed(42)

    os.makedirs(output_dir, exist_ok=True)
    suppliers_file = os.path.join(output_dir, "suppliers_5k.csv")
    shipments_file = os.path.join(output_dir, "shipments_200k.csv")

    # 1. Generate Suppliers
    countries = ["India", "China", "Germany", "USA", "Vietnam", "Japan", "Brazil", "South Korea"]
    sectors = ["Steel", "Chemicals", "Electronics", "Textiles", "Automotive", "Pharmaceuticals"]

    all_supplier_ids = [f"SUP-{1000 + i}" for i in range(1, suppliers_count + 1)]

    # Pre-select 5% of suppliers as systematic greenwashing offenders
    fraud_suppliers = set(random.sample(all_supplier_ids, int(suppliers_count * fraud_rate)))

    with open(suppliers_file, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["SUPPLIER_ID", "SUPPLIER_NAME", "COUNTRY", "INDUSTRY", "TIER"])
        for i, sup_id in enumerate(all_supplier_ids, start=1):
            writer.writerow([
                sup_id,
                f"Vendor_{i}",
                random.choice(countries),
                random.choice(sectors),
                random.choice([1, 2, 3]),
            ])

    print(f"Created {suppliers_file} ({suppliers_count:,} rows, {len(fraud_suppliers):,} fraudulent suppliers)")

    # 2. Stream Shipments directly to CSV
    modes = list(DEFRA_2026_FACTORS.keys())
    chunk_size = 20000

    with open(shipments_file, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "SHIPMENT_ID", "SUPPLIER_ID", "TRANSPORT_MODE",
            "WEIGHT_TONS", "DISTANCE_KM", "REPORTED_CO2_TONS",
        ])

        for chunk in range(shipments_count // chunk_size):
            rows = []
            for _ in range(chunk_size):
                sup_id = random.choice(all_supplier_ids)
                mode = random.choice(modes)
                weight = round(random.uniform(2.0, 250.0), 2)
                dist = round(random.uniform(50.0, 9500.0), 2)

                # Expected actual CO2 tonnage (DESNZ / DEFRA 2026)
                actual_co2 = weight * dist * DEFRA_2026_FACTORS[mode]

                # Fraudulent suppliers systematically under-report by ~80-85%
                if sup_id in fraud_suppliers:
                    reported_co2 = actual_co2 * random.uniform(0.15, 0.25)
                else:
                    reported_co2 = actual_co2 * random.uniform(0.96, 1.04)

                rows.append([
                    f"SHP-{uuid.uuid4().hex[:8].upper()}",
                    sup_id,
                    mode,
                    weight,
                    dist,
                    round(reported_co2, 4),
                ])
            writer.writerows(rows)
            print(f"   ... Streamed {(chunk + 1) * chunk_size:,} / {shipments_count:,} records")

    elapsed = round(time.time() - start_time, 2)
    print(f"Dataset generation complete in {elapsed}s! Output files ready.")


if __name__ == "__main__":
    generate_ecochain_data()
