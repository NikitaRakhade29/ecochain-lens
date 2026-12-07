# EcoChain Lens

EcoChain Lens is a data and machine learning project that helps spot suppliers who may be under-reporting their shipping (Scope 3) carbon emissions.

It calculates how much CO2 each supplier's shipments *should* produce using UK Government (DESNZ / DEFRA) freight emission factors, compares that against what the supplier *reported*, and highlights the biggest gaps in a Streamlit dashboard.

> **Note:** The datasets used here are synthetic (generated for testing and learning). They do not represent real companies.
> 
<img width="1887" height="828" alt="image" src="https://github.com/user-attachments/assets/86afb173-5f91-406e-9c2a-62e65bdc0ab7" />

<img width="1862" height="827" alt="image" src="https://github.com/user-attachments/assets/77629653-76c8-4aef-9ae6-ddd921744dc9" />

<img width="1898" height="802" alt="image" src="https://github.com/user-attachments/assets/9c07b58e-ad63-4be6-bb65-4925078888e7" />


---

## How It Works

1. **Generate data:** Creates 5,000 synthetic suppliers and 200,000 shipments (including planted under-reporters and noisy honest suppliers).
2. **Process in a warehouse:** Loads the data into **DuckDB** (local, offline) or **Snowflake** (cloud) and calculates expected CO2 per supplier using SQL (`Weight × Distance × DEFRA Factor`).
3. **Score risk:** Combines the CO2 gap percentage with a 4-feature **Isolation Forest** model to assign each supplier a risk score (0–100) and a rating (`LOW`, `MEDIUM`, or `HIGH`).
4. **Review in the dashboard:** Lets you explore the results, filter suppliers, upload your own CSV/Excel file, and generate plain-English audit summaries (using a built-in template or optional **Groq AI**).

---

## Project Structure

```text
ecochain-lens/
├── 01_generate_dataset.py       # Creates 5k suppliers, 200k shipments, and ground-truth labels
├── 02_duckdb_fallback.py        # Local offline pipeline using DuckDB (creates ecochain.db)
├── 02_snowflake_setup.sql       # Snowflake database, tables, and stage setup
├── 02_snowflake_pipeline.py     # Cloud pipeline that loads CSVs into Snowflake
├── 03_ml_isolation_forest.py    # Runs the risk scoring and saves SUPPLIER_RISK_SCORES
├── app.py                       # 3-page Streamlit dashboard (Overview, Suppliers, How it works)
├── audit_text.py                # Builds template or Groq AI audit summaries
├── evaluate.py                  # Measures Precision, Recall, and F1 on synthetic test data
├── factors.py                   # Single source of truth for UK DEFRA emission factors
├── risk_engine.py               # Shared validation, aggregation, and Isolation Forest logic
├── sql_templates.py             # Shared SQL query for both DuckDB and Snowflake
├── make_validation_dataset.py   # Generates the 100-row validation_test_dataset.csv
├── validation_test_dataset.csv  # 100-supplier sample dataset for quick testing
└── requirements.txt             # Python dependencies
```

---

## How to Run Locally (DuckDB)

You do not need a Snowflake or Groq account to run this project.

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Generate the dataset
```bash
python 01_generate_dataset.py
```

### 3. Build the local database
```bash
python 02_duckdb_fallback.py
```

### 4. Run the ML risk scoring
```bash
python 03_ml_isolation_forest.py
```

### 5. Check model accuracy (optional)
```bash
python evaluate.py --validation --warehouse
```

### 6. Launch the dashboard
```bash
streamlit run app.py
```

---

## Optional: Cloud & AI Setup

If you want to use **Snowflake** instead of DuckDB, or **Groq** for AI-written audit notes, set these environment variables (or add them to a `.env` file, which is ignored by Git):

```bash
# Optional: AI-written audit summaries
GROQ_API_KEY=your_groq_api_key

# Optional: Snowflake cloud warehouse (run 02_snowflake_setup.sql in Snowflake first)
SNOWFLAKE_ACCOUNT=your_account
SNOWFLAKE_USER=your_username
SNOWFLAKE_PASSWORD=your_password
```

Then run `python 02_snowflake_pipeline.py` instead of the DuckDB script.

---

## Tech Stack

- **Language:** Python
- **Data Warehouse:** DuckDB (local) / Snowflake (cloud)
- **Machine Learning:** scikit-learn (Isolation Forest), pandas
- **Dashboard:** Streamlit, Altair
- **AI Summaries (optional):** Groq API (`llama-3.3-70b-versatile`)

---

## Limitations & Disclaimer

- A high CO2 gap is a starting point for asking questions, not proof of fraud. Differences in routes, vehicle types, or calculation methods can also cause gaps.
- Before using this for real reporting, verify the four emission factors in `factors.py` against the official UK Government DESNZ/DEFRA spreadsheet.
- Audit summaries are informational only and are not legal, financial, or regulatory advice.

---

## Author

**Nikita Rakhade** — [LinkedIn](https://linkedin.com/in/nikita-rakhade) | [GitHub](https://github.com/NikitaRakhade29)
