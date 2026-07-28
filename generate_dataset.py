import csv
import random
import uuid
import time
import os

def generate_ecochain_data(suppliers_count=5000, shipments_count=200000, output_dir="."):
    print(f"⚡ Generating EcoChain Lens Dataset: {suppliers_count:,} Suppliers & {shipments_count:,} Shipments...")
    start_time = time.time()

    os.makedirs(output_dir, exist_ok=True)
    suppliers_file = os.path.join(output_dir, "suppliers_5k.csv")
    shipments_file = os.path.join(output_dir, "shipments_200k.csv")

    # 1. Generate 5,000 Suppliers
    countries = ["India", "China", "Germany", "USA", "Vietnam", "Japan", "Brazil", "South Korea"]
    sectors = ["Steel", "Chemicals", "Electronics", "Textiles", "Automotive", "Pharmaceuticals"]

    with open(suppliers_file, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["SUPPLIER_ID", "SUPPLIER_NAME", "COUNTRY", "INDUSTRY", "TIER"])
        for i in range(1, suppliers_count + 1):
            writer.writerow([
                f"SUP-{1000+i}",
                f"Vendor_{i}",
                random.choice(countries),
                random.choice(sectors),
                random.choice([1, 2, 3])
            ])

    print(f"✅ Created {suppliers_file} ({suppliers_count:,} rows)")

    # 2. Stream 200,000 Shipments directly to CSV
    modes = ["AIR", "SEA", "TRUCK", "RAIL"]
    mode_factors = {"AIR": 0.0005, "TRUCK": 0.000105, "RAIL": 0.00003, "SEA": 0.000012}

    chunk_size = 20000

    with open(shipments_file, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["SHIPMENT_ID", "SUPPLIER_ID", "TRANSPORT_MODE", "WEIGHT_TONS", "DISTANCE_KM", "REPORTED_CO2_TONS"])
        
        for chunk in range(shipments_count // chunk_size):
            rows = []
            for _ in range(chunk_size):
                sup_id = f"SUP-{random.randint(1001, 1000 + suppliers_count)}"
                mode = random.choice(modes)
                weight = round(random.uniform(2.0, 250.0), 2)
                dist = round(random.uniform(50.0, 9500.0), 2)
                
                # Expected actual CO2 tonnage
                actual_co2 = weight * dist * mode_factors[mode]
                
                # Inject 5% Greenwashing Fraud (Reporting 85% LESS CO2)
                is_fraud = random.random() < 0.05
                reported_co2 = actual_co2 * 0.15 if is_fraud else actual_co2 * random.uniform(0.96, 1.04)
                
                rows.append([
                    f"SHP-{uuid.uuid4().hex[:8].upper()}",
                    sup_id,
                    mode,
                    weight,
                    dist,
                    round(reported_co2, 4)
                ])
            writer.writerows(rows)
            print(f"   ... Streamed {(chunk+1)*chunk_size:,} / {shipments_count:,} records")

    elapsed = round(time.time() - start_time, 2)
    print(f"🎉 Dataset generation complete in {elapsed}s! Output files ready.")

if __name__ == "__main__":
    generate_ecochain_data()
