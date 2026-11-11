# EcoChain Lens: Scope 3 Carbon Audit and Greenwashing Detection Platform

## Overview

**EcoChain Lens** is a big data and AI prototype for auditing supply chain (Scope 3) carbon emissions. It is built on **Snowflake**, **Snowpark Python**, an **Isolation Forest** anomaly model, and a **generative AI** summarizer.

The platform:

- Calculates expected Scope 3 emissions from shipment records using **DEFRA emission factors**.
- Flags suspicious under-reporting (possible greenwashing) with a hybrid of machine learning and a rule-based check.
- Generates executive audit summaries through an LLM.
- Presents everything in a multi-page Streamlit console.

![EcoChain Lens dashboard screenshot](https://github.com/user-attachments/assets/92df7dd2-eac6-4de6-bebf-9d09b48ede21)

> **Note:** The datasets in this repository are synthetic and were generated for demonstration and testing. They do not contain real company data.

---

## System Architecture

```text
CSV / Excel file -> Snowflake Stage (@CSV_STAGE) -> Snowpark CO2 Transforms -> Isolation Forest (Risk Engine) -> LLM Audit Summary -> Streamlit Console
```

| Layer | Component | Role |
| :--- | :--- | :--- |
| Ingestion | `@CSV_STAGE` / file uploader | Loads supplier shipment transactions from CSV or Excel files |
| Storage | Snowflake data warehouse (`ECOCHAIN_DB`) | Stores the shipment records (the synthetic dataset has 200,000 rows) |
| In-database compute | Snowpark Python API | Calculates expected CO2 emissions inside Snowflake: `Weight x Distance x DEFRA emission factor` |
| Risk engine | Isolation Forest (scikit-learn) + rule | Unsupervised multivariate anomaly detection, combined with a rule that flags a discrepancy of 40% or more |
| Audit summarizer | Groq Cloud LLM API | Writes audit findings, possible CBAM risk exposure, and suggested actions |
| Interface | Streamlit | Multi-page console with an Executive Dashboard, ML Engine, and Supply Grid |

---

## Features

- **Snowflake warehouse:** Columnar storage with in-database Snowpark DataFrame processing.
- **DEFRA-based emission model:** Calculates expected emissions for air, sea, road, and rail freight.
- **Hybrid risk engine:** Combines a 6-feature Isolation Forest with a deterministic 40% discrepancy threshold.
- **LLM audit summaries:** Generates a plain-language report covering likely causes and CBAM-related risk.
- **Live telemetry (optional):** Pulls data from the Open-Meteo REST API to monitor pollution near global shipping ports.
- **Custom uploader:** Lets users upload their own CSV or Excel shipment files.

---

## Model Validation

The model was evaluated on a 100-row validation set (`validation_test_dataset.csv`) in which **10% of the records are injected under-reporting anomalies**.

| Metric | Score |
| :--- | :--- |
| Precision | 71.4% |
| Recall | 100.0% |
| F1-score | 83.3% |

The model caught all injected anomalies (no false negatives) but also flagged some normal records (false positives).

> **Limitations:** The validation set is small and synthetic, so these scores show the approach works on controlled data. They are not a guarantee of performance on real supply chain data. The 200,000-row dataset created by `generate_dataset.py` is a separate dataset and uses a 5% injected anomaly rate.

---

## Getting Started

### Prerequisites

- Python 3.9 or later
- A Snowflake account (optional; see the local option below)
- A Groq API key for the LLM audit summaries

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure credentials

Create a `.env` file (or set environment variables) with your own values. Never commit this file to GitHub.

```bash
GROQ_API_KEY=your_groq_api_key
# Snowflake credentials, only needed for the cloud option
SNOWFLAKE_ACCOUNT=your_account
SNOWFLAKE_USER=your_user
SNOWFLAKE_PASSWORD=your_password
```

### 3. Generate the dataset

```bash
python generate_dataset.py
```

This creates a synthetic dataset of 200,000 shipment transactions.

### 4. Process the data (choose one option)

**Option A: Snowflake (cloud)**

```bash
# Run snowflake_setup.sql in Snowflake first to create the database, tables, and stage
python snowflake_pipeline.py
```

**Option B: DuckDB (local, no Snowflake account needed)**

```bash
python duckdb_fallback.py
```

### 5. Train and run the anomaly model

```bash
python ml_isolation_forest.py
```

### 6. Launch the dashboard

```bash
streamlit run app.py
```

---

## Repository Structure

```text
ecochain-lens/
├── app.py                       # Streamlit multi-page dashboard
├── snowflake_setup.sql          # Snowflake schema and stage creation (DDL)
├── snowflake_pipeline.py        # Snowpark pipeline and COPY INTO loader
├── duckdb_fallback.py           # Local offline fallback using DuckDB
├── ml_isolation_forest.py       # Isolation Forest risk model
├── generate_dataset.py          # Generates 200k synthetic records (5% anomalies)
├── validation_test_dataset.csv  # 100-row validation set (10% anomalies)
├── requirements.txt             # Python dependencies
└── README.md                    # Project documentation
```

---

## Tech Stack

Python, Snowflake, Snowpark, DuckDB, scikit-learn (Isolation Forest), Groq LLM API, Streamlit, Open-Meteo API

---

## Disclaimer

The LLM-generated audit summaries, including any CBAM risk statements, are informational only and are not legal, financial, or regulatory advice. Always verify results with a qualified professional.

---

## Author

**Nikita Rakhade**: [LinkedIn](https://linkedin.com/in/nikita-rakhade) | [GitHub](https://github.com/NikitaRakhade29)
