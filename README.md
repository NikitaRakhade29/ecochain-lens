# EcoChain Lens — AI-Powered Scope 3 Carbon Audit & Greenwashing Detection Platform

## Overview

**EcoChain Lens** is an enterprise Big Data + AI platform built on **Snowflake Cloud Data Warehouse**, **Snowpark Python**, **Isolation Forest Machine Learning**, and **Generative AI**. It enables enterprises to calculate Scope 3 supply chain carbon emissions using DEFRA factor physics models, detect suspicious greenwashing under-reporting through hybrid anomaly detection, and generate executive audit dossiers.

<img width="1844" height="882" alt="image" src="https://github.com/user-attachments/assets/92df7dd2-eac6-4de6-bebf-9d09b48ede21" />


---

## 📐 System Architecture

```text
CSV / Ingestion File ➔ Snowflake Stage (@CSV_STAGE) ➔ Snowpark In-Database CO₂ Transforms ➔ Isolation Forest ML (Risk Engine) ➔ GenAI Audit Dossier ➔ Streamlit Console
```

### Architecture Layer Breakdown

| Layer | Component | Technical Role |
| :--- | :--- | :--- |
| **Ingestion** | `@CSV_STAGE` / File Uploader | Ingests multi-tier supplier shipment transactions (CSV/Excel) |
| **Cloud Storage** | **Snowflake DWH (`ECOCHAIN_DB`)** | Scalable columnar cloud warehouse managing 200,000+ shipment records |
| **In-Database Compute** | **Snowpark Python API** | Executes distributed Scope 3 CO₂ calculations ($\text{Weight} \times \text{Distance} \times \text{DEFRA Factor}$) |
| **Hybrid ML Engine** | **Isolation Forest (Scikit-Learn)** | Unsupervised multivariate anomaly detection + deterministic $\ge 40\%$ discrepancy rule |
| **Audit Summarizer** | **Groq Cloud / LLM API** | Generates executive audit findings, CBAM penalty risk exposure, and action plans |
| **Interface** | **Streamlit Console** | Multi-page enterprise console with Executive Dashboard, ML Engine, and Supply Grid |

---

## ✨ Core Features

- ❄️ **Snowflake Cloud Warehouse**: Enterprise OLAP architecture with in-database Snowpark DataFrame compute.
- 📐 **DEFRA Physics Math**: Calculates expected emissions across Air, Sea, Road Trucking, and Rail freight modes.
- 🛡️ **Hybrid Risk Engine**: Combines 6-variable Isolation Forest ML with a deterministic 40% discrepancy threshold.
- 📜 **Executive Audit Dossiers**: GenAI-powered compliance reports detailing root cause analysis and CBAM regulation risks.
- 📡 **Real-Time Live Telemetry Stream**: Connects to Open-Meteo REST API for live global shipping port pollution monitoring.
- 🎨 **Enterprise Pastel UI**: Multi-page dashboard with soft pastel color theme and isolated custom CSV/Excel uploader.

---

## 📊 Anomaly Model Validation Performance

Evaluated against a controlled validation dataset with 10% injected under-reporting anomalies:

| Metric | Score | Performance Level |
| :--- | :--- | :--- |
| **Precision** | **71.4%** | High Quality |
| **Recall** | **100.0%** | Zero False Negatives |
| **F1-Score** | **83.3%** | Excellent |

---

## ⚡ Quickstart & Execution

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate 200,000 transaction dataset
python generate_dataset.py

# 3. Execute in-database processing (DuckDB or Snowflake)
python duckdb_fallback.py

# 4. Run Machine Learning Isolation Forest model
python ml_isolation_forest.py

# 5. Launch Streamlit Executive Console
streamlit run app.py
```

---

## 📁 Repository Directory Structure

```text
ecochain-lens/
├── app.py                      # Streamlit 5-page enterprise dashboard UI
├── snowflake_setup.sql         # Snowflake DWH DDL schema and stage creation
├── snowflake_pipeline.py      # Snowpark Python pipeline & COPY INTO cloud loader
├── duckdb_fallback.py          # Local offline OLAP fallback database engine
├── ml_isolation_forest.py      # Scikit-Learn Isolation Forest risk model
├── generate_dataset.py         # 200k synthetic dataset generator with 5% fraud
├── validation_test_dataset.csv # Controlled 100-row validation dataset
├── requirements.txt            # Python dependencies
└── README.md                   # Project documentation
```
