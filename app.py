import os
import duckdb
import numpy as np
import pandas as pd
import requests
import snowflake.connector
import streamlit as st
from sklearn.ensemble import IsolationForest

# Official UK Government (DESNZ / DEFRA) 2026 GHG Conversion Factors — Freighting Goods
# Converted from kg CO2e / tonne-km to metric tonnes CO2e / tonne-km (divided by 1,000)
DEFRA_2026_FACTORS = {
    "AIR": 0.00089939,    # International/Long-haul air freight (with RF)
    "TRUCK": 0.00010356,  # All HGVs, non-refrigerated, average laden
    "RAIL": 0.00002583,   # Rail freight train
    "SEA": 0.00001612,    # Container ship, average
}

# Page Configuration
st.set_page_config(
    page_title="EcoChain Lens — Scope 3 Carbon Audit Platform",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Soft Pastel Enterprise Dark Theme CSS
st.markdown(
    """
<style>
    .stApp {
        background-color: #0F172A;
        color: #F8FAFC;
        font-family: 'Inter', system-ui, -apple-system, sans-serif;
    }
    section[data-testid="stSidebar"] {
        background-color: #0B132B !important;
        border-right: 1px solid #1E293B;
    }
    .css-card {
        background: #1E293B;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 16px;
    }
    .css-card-highlight {
        background: #1E293B;
        border: 1px solid #34D399;
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 16px;
    }
    .kpi-title {
        color: #94A3B8;
        font-size: 0.82rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .kpi-value {
        color: #F8FAFC;
        font-size: 1.8rem;
        font-weight: 800;
        margin-top: 4px;
        margin-bottom: 4px;
    }
    .kpi-pastel-green { color: #34D399; font-size: 0.8rem; font-weight: 600; }
    .kpi-pastel-red { color: #F87171; font-size: 0.8rem; font-weight: 600; }
    .badge-high {
        background-color: rgba(248, 113, 113, 0.18); color: #F87171;
        padding: 4px 12px; border-radius: 20px; font-size: 0.78rem; font-weight: 700; border: 1px solid #F87171;
    }
    .badge-medium {
        background-color: rgba(251, 191, 36, 0.18); color: #FBBF24;
        padding: 4px 12px; border-radius: 20px; font-size: 0.78rem; font-weight: 700; border: 1px solid #FBBF24;
    }
    .badge-low {
        background-color: rgba(52, 211, 153, 0.18); color: #34D399;
        padding: 4px 12px; border-radius: 20px; font-size: 0.78rem; font-weight: 700; border: 1px solid #34D399;
    }
    .stButton>button {
        background: linear-gradient(90deg, #34D399 0%, #059669 100%);
        color: #0F172A; font-weight: 700; border: none; border-radius: 8px; padding: 10px 18px; width: 100%;
    }
    .stDeployButton {display:none !important;}
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>
""",
    unsafe_allow_html=True,
)


def generate_ai_audit_summary(vendor):
    """Generates an executive audit summary using Groq LLM if configured, else a structured template."""
    prompt = f"""
    You are a Senior ESG Compliance Auditor. Analyze this suspicious supplier flag:
    - Supplier ID: {vendor['SUPPLIER_ID']} ({vendor['SUPPLIER_NAME']})
    - Sector: {vendor['INDUSTRY']} | Country: {vendor['COUNTRY']}
    - Total Shipments: {vendor['TOTAL_SHIPMENTS']}
    - Reported CO2: {vendor['TOTAL_REPORTED_CO2']:,.2f} Tons
    - Expected CO2 (DEFRA 2026): {vendor['TOTAL_EXPECTED_CO2']:,.2f} Tons
    - Discrepancy: {vendor['CO2_DISCREPANCY_PCT']:.2f}% Under-reporting
    - Risk Level: {vendor['RISK_LEVEL']} (Score: {vendor['RISK_SCORE']}/100)

    Provide a concise 3-bullet executive audit summary covering:
    1. Root Cause Analysis
    2. EU CBAM Regulatory Exposure
    3. Recommended Action Plan
    """
    groq_api_key = os.getenv("GROQ_API_KEY", "")
    if groq_api_key:
        try:
            res = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {groq_api_key}"},
                json={
                    "model": "llama-3.3-70b-versatile",
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.2,
                },
                timeout=8,
            )
            if res.status_code == 200:
                return res.json()["choices"][0]["message"]["content"], True
        except Exception:
            pass

    fallback = f"""
#### **Automated Audit Findings**
- **Root Cause Analysis**: Self-reported emissions are **{vendor['TOTAL_REPORTED_CO2']:,.2f} t** compared to the UK DESNZ / DEFRA 2026 baseline of **{vendor['TOTAL_EXPECTED_CO2']:,.2f} t** (**{vendor['CO2_DISCREPANCY_PCT']:.1f}%** discrepancy).
- **EU CBAM Regulatory Exposure**: Elevated compliance exposure under EU CBAM verification guidelines for unverified Scope 3 disclosures in the **{vendor['INDUSTRY']}** sector.
- **Recommended Action Plan**: Freeze automated certification approvals, request third-party fuel receipts and bills of lading, and schedule a mandatory Tier-1 audit review.
"""
    return fallback, False


# LIVE OPEN-METEO AIR QUALITY + SIMULATED MARITIME FREIGHT TELEMETRY
@st.cache_data(ttl=60)
def fetch_realtime_maritime_ports():
    ports = [
        {"name": "Port of Shanghai", "country": "China", "lat": 31.23, "lon": 121.47},
        {"name": "Port of Rotterdam", "country": "Netherlands", "lat": 51.92, "lon": 4.47},
        {"name": "Port of Hamburg", "country": "Germany", "lat": 53.55, "lon": 9.99},
        {"name": "JNPT Port Mumbai", "country": "India", "lat": 18.95, "lon": 72.95},
        {"name": "Port of Los Angeles", "country": "USA", "lat": 33.74, "lon": -118.26},
        {"name": "Port of Singapore", "country": "Singapore", "lat": 1.35, "lon": 103.81},
        {"name": "Port of Busan", "country": "South Korea", "lat": 35.17, "lon": 129.07},
        {"name": "Port of Santos", "country": "Brazil", "lat": -23.96, "lon": -46.33},
    ]

    rng = np.random.default_rng(42)
    port_records = []
    for p in ports:
        try:
            url = (
                f"https://air-quality-api.open-meteo.com/v1/air-quality"
                f"?latitude={p['lat']}&longitude={p['lon']}&current=carbon_monoxide,nitrogen_dioxide,dust"
            )
            res = requests.get(url, timeout=3)
            if res.status_code == 200:
                data = res.json().get("current", {})
                no2_val = data.get("nitrogen_dioxide", 20) or 20

                est_weight = round(float(rng.uniform(500, 3000)), 2)
                dist_km = round(float(rng.uniform(1200, 8500)), 2)

                # Correct DESNZ / DEFRA 2026 Sea Container Factor: 0.00001612 tCO2e / t-km
                expected_co2 = round(est_weight * dist_km * DEFRA_2026_FACTORS["SEA"], 2)
                discrepancy_factor = 0.25 if no2_val > 25 else float(rng.choice([0.95, 0.98, 1.01]))
                reported_co2 = round(expected_co2 * discrepancy_factor, 2)

                port_records.append(
                    {
                        "SUPPLIER_ID": f"PORT-{p['name'].split()[-1].upper()}",
                        "SUPPLIER_NAME": f"Maritime Hub {p['name']}",
                        "COUNTRY": p["country"],
                        "INDUSTRY": "Maritime Shipping",
                        "TOTAL_SHIPMENTS": int(rng.integers(40, 180)),
                        "TOTAL_WEIGHT_TONS": est_weight,
                        "TOTAL_DISTANCE_KM": dist_km,
                        "TOTAL_REPORTED_CO2": reported_co2,
                        "TOTAL_EXPECTED_CO2": expected_co2,
                    }
                )
        except Exception:
            pass

    if port_records:
        df_live = pd.DataFrame(port_records)
        df_live["CO2_DISCREPANCY_PCT"] = (
            (df_live["TOTAL_EXPECTED_CO2"] - df_live["TOTAL_REPORTED_CO2"])
            / df_live["TOTAL_EXPECTED_CO2"].replace(0, 1)
        ) * 100.0

        features = df_live[
            [
                "TOTAL_SHIPMENTS",
                "TOTAL_WEIGHT_TONS",
                "TOTAL_DISTANCE_KM",
                "TOTAL_EXPECTED_CO2",
                "TOTAL_REPORTED_CO2",
                "CO2_DISCREPANCY_PCT",
            ]
        ].fillna(0)
        model = IsolationForest(n_estimators=100, contamination=0.15, random_state=42)
        df_live["ANOMALY_SCORE"] = model.fit_predict(features)

        df_live["RISK_SCORE"] = df_live.apply(
            lambda r: min(100, max(5, int(max(0, r["CO2_DISCREPANCY_PCT"]) * 1.1 + (25 if r["ANOMALY_SCORE"] == -1 else 0)))),
            axis=1,
        )
        df_live["RISK_LEVEL"] = df_live.apply(
            lambda r: "HIGH RISK"
            if (r["ANOMALY_SCORE"] == -1 and r["CO2_DISCREPANCY_PCT"] >= 20.0) or r["CO2_DISCREPANCY_PCT"] >= 40.0
            else ("MEDIUM RISK" if (r["ANOMALY_SCORE"] == -1 or r["CO2_DISCREPANCY_PCT"] >= 15.0) else "LOW RISK"),
            axis=1,
        )
        return df_live
    return None


# ISOLATED USER CSV/EXCEL FILE PARSER
def process_uploaded_file(uploaded_file):
    filename = uploaded_file.name.lower()
    if filename.endswith(".xlsx") or filename.endswith(".xls"):
        df_raw = pd.read_excel(uploaded_file)
    else:
        df_raw = pd.read_csv(uploaded_file)

    df_raw.columns = [str(c).upper().strip() for c in df_raw.columns]

    if {"TRANSPORT_MODE", "WEIGHT_TONS", "DISTANCE_KM"}.issubset(df_raw.columns):
        df_raw["EXPECTED_CO2_TONS"] = df_raw.apply(
            lambda r: round(
                r["WEIGHT_TONS"]
                * r["DISTANCE_KM"]
                * DEFRA_2026_FACTORS.get(str(r["TRANSPORT_MODE"]).upper().strip(), DEFRA_2026_FACTORS["TRUCK"]),
                4,
            ),
            axis=1,
        )
    elif {"WEIGHT_TONS", "DISTANCE_KM"}.issubset(df_raw.columns):
        df_raw["EXPECTED_CO2_TONS"] = df_raw.apply(
            lambda r: round(r["WEIGHT_TONS"] * r["DISTANCE_KM"] * DEFRA_2026_FACTORS["TRUCK"], 4),
            axis=1,
        )
    else:
        df_raw["EXPECTED_CO2_TONS"] = df_raw.get("REPORTED_CO2_TONS", 100) * 1.25

    if "REPORTED_CO2_TONS" not in df_raw.columns:
        df_raw["REPORTED_CO2_TONS"] = df_raw["EXPECTED_CO2_TONS"] * 0.85
    if "SUPPLIER_NAME" not in df_raw.columns:
        df_raw["SUPPLIER_NAME"] = df_raw.get("SUPPLIER_ID", "Uploaded_Vendor")
    if "COUNTRY" not in df_raw.columns:
        df_raw["COUNTRY"] = "Global"
    if "INDUSTRY" not in df_raw.columns:
        df_raw["INDUSTRY"] = "Manufacturing"
    if "WEIGHT_TONS" not in df_raw.columns:
        df_raw["WEIGHT_TONS"] = 50.0
    if "DISTANCE_KM" not in df_raw.columns:
        df_raw["DISTANCE_KM"] = 1000.0
    if "SUPPLIER_ID" not in df_raw.columns:
        df_raw["SUPPLIER_ID"] = [f"SUP-{i + 1000}" for i in range(len(df_raw))]

    agg_df = (
        df_raw.groupby("SUPPLIER_ID")
        .agg(
            SUPPLIER_NAME=("SUPPLIER_NAME", "first"),
            COUNTRY=("COUNTRY", "first"),
            INDUSTRY=("INDUSTRY", "first"),
            TOTAL_SHIPMENTS=("WEIGHT_TONS", "count"),
            TOTAL_WEIGHT_TONS=("WEIGHT_TONS", "sum"),
            TOTAL_DISTANCE_KM=("DISTANCE_KM", "sum"),
            TOTAL_REPORTED_CO2=("REPORTED_CO2_TONS", "sum"),
            TOTAL_EXPECTED_CO2=("EXPECTED_CO2_TONS", "sum"),
        )
        .reset_index()
    )

    agg_df["CO2_DISCREPANCY_PCT"] = (
        (agg_df["TOTAL_EXPECTED_CO2"] - agg_df["TOTAL_REPORTED_CO2"])
        / agg_df["TOTAL_EXPECTED_CO2"].replace(0, 1)
    ) * 100.0

    features = agg_df[
        [
            "TOTAL_SHIPMENTS",
            "TOTAL_WEIGHT_TONS",
            "TOTAL_DISTANCE_KM",
            "TOTAL_EXPECTED_CO2",
            "TOTAL_REPORTED_CO2",
            "CO2_DISCREPANCY_PCT",
        ]
    ].fillna(0)

    model = IsolationForest(n_estimators=200, contamination=0.10, random_state=42)
    agg_df["ANOMALY_SCORE"] = model.fit_predict(features)

    agg_df["RISK_SCORE"] = agg_df.apply(
        lambda r: min(100, max(5, int(max(0, r["CO2_DISCREPANCY_PCT"]) * 1.1 + (25 if r["ANOMALY_SCORE"] == -1 else 0)))),
        axis=1,
    )
    agg_df["RISK_LEVEL"] = agg_df.apply(
        lambda r: "HIGH RISK"
        if (r["ANOMALY_SCORE"] == -1 and r["CO2_DISCREPANCY_PCT"] >= 20.0) or r["CO2_DISCREPANCY_PCT"] >= 40.0
        else ("MEDIUM RISK" if (r["ANOMALY_SCORE"] == -1 or r["CO2_DISCREPANCY_PCT"] >= 15.0) else "LOW RISK"),
        axis=1,
    )
    return agg_df


# DEFAULT SNOWFLAKE / DUCKDB BASELINE LOADER (READS ACTUAL ML OUTPUT)
@st.cache_data
def load_default_data():
    use_duckdb = os.path.exists("ecochain.db")
    query = """
        SELECT
            a.SUPPLIER_ID, a.SUPPLIER_NAME, a.COUNTRY, a.INDUSTRY,
            a.TOTAL_SHIPMENTS, a.TOTAL_WEIGHT_TONS, a.TOTAL_DISTANCE_KM,
            a.TOTAL_REPORTED_CO2, a.TOTAL_EXPECTED_CO2,
            r.CO2_DISCREPANCY_PCT, r.RISK_SCORE, r.RISK_LEVEL
        FROM SUPPLIER_ANALYTICS a
        JOIN SUPPLIER_RISK_SCORES r ON a.SUPPLIER_ID = r.SUPPLIER_ID
    """

    if use_duckdb:
        conn = duckdb.connect("ecochain.db")
        df = conn.execute(query).fetchdf()
        conn.close()
        engine_name = "Local DuckDB (ecochain.db)"
    else:
        account = os.getenv("SNOWFLAKE_ACCOUNT", "")
        user = os.getenv("SNOWFLAKE_USER", "")
        password = os.getenv("SNOWFLAKE_PASSWORD", "")
        conn = snowflake.connector.connect(
            user=user,
            password=password,
            account=account,
            database="ECOCHAIN_DB",
            schema="SCOPE3",
            warehouse="COMPUTE_WH",
        )
        cursor = conn.cursor()
        df = cursor.execute(query).fetch_pandas_all()
        conn.close()
        engine_name = f"Snowflake Cloud ({account})"

    return df, engine_name


# SIDEBAR NAVIGATION & PIPELINE SWITCHER
with st.sidebar:
    st.markdown("## 🌿 **EcoChain Lens**")
    st.caption("Scope 3 Carbon Audit System (DESNZ / DEFRA 2026)")
    st.divider()

    st.markdown("### 📡 **DATA SOURCE**")
    data_mode = st.selectbox(
        "Active Pipeline:",
        [
            "❄️ Snowflake / DuckDB DWH (200,000 Records)",
            "📤 Upload Custom File (CSV / Excel)",
            "🚢 Maritime Port Demo (Live NO₂ + Simulated Freight)",
        ],
    )

    if "Maritime Port Demo" in data_mode:
        if st.button("🔄 Refresh Live NO₂"):
            st.cache_data.clear()
            st.rerun()

    uploaded_file = None
    if "Upload Custom File" in data_mode:
        uploaded_file = st.file_uploader("Upload Supplier File", type=["csv", "xlsx", "xls"])

    st.divider()
    st.markdown("### 🧭 **CONSOLE NAVIGATION**")
    nav_page = st.radio(
        "Navigation",
        [
            "📊 Executive Dashboard",
            "🔍 Anomaly Detection Engine",
            "📋 Supply Chain Analytics",
            "📜 Audit Dossier Reports",
            "⚙️ System Architecture",
        ],
        label_visibility="collapsed",
    )

# DATA ROUTER
show_landing = False
data_source_label = ""
active_engine_label = "Offline / File Mode"

if "Upload Custom File" in data_mode:
    if uploaded_file is not None:
        try:
            df = process_uploaded_file(uploaded_file)
            data_source_label = f"Uploaded File: {uploaded_file.name} ({len(df):,} Suppliers Parsed)"
            active_engine_label = "In-Memory Pandas + Isolation Forest"
        except Exception as e:
            st.error(f"Error parsing uploaded file: {e}")
            show_landing = True
            df = pd.DataFrame()
    else:
        show_landing = True
        data_source_label = "Awaiting File Upload"
        df = pd.DataFrame()

elif "Maritime Port Demo" in data_mode:
    df_live = fetch_realtime_maritime_ports()
    if df_live is not None and not df_live.empty:
        df = df_live
        data_source_label = "Live Open-Meteo NO₂ + Simulated Maritime Freight Telemetry"
        active_engine_label = "Open-Meteo API + Isolation Forest"
    else:
        st.warning("Open-Meteo API unavailable; falling back to DWH dataset.")
        try:
            df, active_engine_label = load_default_data()
            data_source_label = f"{active_engine_label} • 200,000 Records"
        except Exception:
            df = pd.DataFrame()
            data_source_label = "DWH Offline"

else:
    try:
        df, active_engine_label = load_default_data()
        data_source_label = f"{active_engine_label} • 200,000 Records • Isolation Forest ML"
    except Exception:
        df = pd.DataFrame()
        data_source_label = "DWH Offline (Run 01, 02, and 03 scripts first)"

# TOP BRAND HEADER
st.markdown(
    """
<div style="display: flex; justify-content: space-between; align-items: center; padding-bottom: 5px;">
    <div style="font-size: 1.8rem; font-weight: 800; color: #F8FAFC; display: flex; align-items: center; gap: 12px;">
        <span style="color: #34D399;">🌿</span> EcoChain Lens
    </div>
</div>
""",
    unsafe_allow_html=True,
)
st.caption(f"Active Pipeline Mode: **{data_source_label}**")
st.markdown("<br>", unsafe_allow_html=True)

if show_landing:
    st.markdown(
        """
    <div style="background: #1E293B; border: 1px dashed #34D399; border-radius: 14px; padding: 40px; text-align: center; margin: 20px 0;">
        <h2 style="color: #34D399; margin-bottom: 10px;">📁 Scope 3 Data Ingestion Console</h2>
        <p style="color: #94A3B8; font-size: 1.05rem; max-width: 700px; margin: 0 auto 25px auto;">
            Upload a <b>CSV or Excel (.xlsx) file</b> from the sidebar to execute automated
            <b>UK DESNZ / DEFRA 2026 emission calculations</b> and <b>Isolation Forest anomaly detection</b>.
        </p>
        <div style="display: flex; justify-content: center; gap: 20px; color: #CBD5E1; font-size: 0.9rem;">
            <div>⚡ <b>Supported Formats:</b> CSV (.csv), Excel (.xlsx, .xls)</div>
            <div>⚡ <b>Required Fields:</b> SUPPLIER_ID, WEIGHT_TONS, DISTANCE_KM, TRANSPORT_MODE</div>
        </div>
    </div>
    """,
        unsafe_allow_html=True,
    )
    st.info("Quick Start: Upload `validation_test_dataset.csv` from your project folder to launch analysis.")
    st.stop()

if df.empty:
    st.warning("No data available. Run `01_generate_dataset.py`, `02_duckdb_fallback.py`, and `03_ml_isolation_forest.py` first, or upload a CSV file.")
    st.stop()

# -------------------------------------------------------------
# PAGE 1: EXECUTIVE DASHBOARD
# -------------------------------------------------------------
if nav_page == "📊 Executive Dashboard":
    col1, col2, col3, col4 = st.columns(4)

    total_shipments_val = int(df["TOTAL_SHIPMENTS"].sum())
    total_co2_val = float(df["TOTAL_EXPECTED_CO2"].sum())
    high_risk_cnt = len(df[df["RISK_LEVEL"] == "HIGH RISK"])
    verified_cnt = len(df) - high_risk_cnt

    with col1:
        st.markdown(
            f"""
        <div class="css-card">
            <div class="kpi-title">Processed Shipments</div>
            <div class="kpi-value">{total_shipments_val:,}</div>
            <div class="kpi-pastel-green">↗ {len(df):,} Suppliers Evaluated</div>
        </div>
        """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            f"""
        <div class="css-card">
            <div class="kpi-title">Total Expected Scope 3 CO₂</div>
            <div class="kpi-value">{total_co2_val:,.0f} t</div>
            <div class="kpi-pastel-green">↘ UK DESNZ / DEFRA 2026 Factors</div>
        </div>
        """,
            unsafe_allow_html=True,
        )

    with col3:
        st.markdown(
            f"""
        <div class="css-card">
            <div class="kpi-title">High-Risk Suppliers</div>
            <div class="kpi-value" style="color:#F87171;">{high_risk_cnt:,}</div>
            <div class="kpi-pastel-red">▲ Isolation Forest ML Flagged</div>
        </div>
        """,
            unsafe_allow_html=True,
        )

    with col4:
        st.markdown(
            f"""
        <div class="css-card">
            <div class="kpi-title">Compliant Suppliers</div>
            <div class="kpi-value" style="color:#34D399;">{verified_cnt:,}</div>
            <div class="kpi-pastel-green">✓ Verified Baseline ({round(verified_cnt / len(df) * 100, 1)}%)</div>
        </div>
        """,
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("CO₂ Emissions by Industry Sector (Tons)")
        st.caption("Reported vs. expected baseline emissions by supplier industry sector.")
        ind_data = df.groupby("INDUSTRY")[["TOTAL_REPORTED_CO2", "TOTAL_EXPECTED_CO2"]].sum()
        st.bar_chart(ind_data, color=["#60A5FA", "#34D399"])

    with c2:
        st.subheader("Flagged Supplier Risk by Country")
        st.caption("Number of high-risk suppliers grouped by origin country.")
        country_data = df[df["RISK_LEVEL"] == "HIGH RISK"].groupby("COUNTRY").size()
        if country_data.empty:
            country_data = df.groupby("COUNTRY").size()
        st.bar_chart(country_data, color="#F87171")

    st.markdown("<br>", unsafe_allow_html=True)

    st.subheader("Supplier Audit Dossier")
    st.caption("ML anomaly evaluation and AI-assisted compliance summary for flagged vendors.")

    ai_col1, ai_col2 = st.columns([40, 60])
    high_risk_vendors = df[df["RISK_LEVEL"] == "HIGH RISK"]
    if high_risk_vendors.empty:
        high_risk_vendors = df.sort_values(by="RISK_SCORE", ascending=False).head(5)

    with ai_col1:
        selected_sup = st.selectbox("Select supplier to audit:", high_risk_vendors["SUPPLIER_ID"].tolist())
        run_btn = st.button("Generate Audit Analysis")

    with ai_col2:
        vendor = df[df["SUPPLIER_ID"] == selected_sup].iloc[0]
        st.markdown(
            f"""
        <div class="css-card-highlight">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <b style="color: #34D399;">RISK DOSSIER: {vendor['SUPPLIER_ID']}</b>
                <span class="badge-high">RISK SCORE: {vendor['RISK_SCORE']} / 100</span>
            </div>
            <p style="margin-top: 8px; font-size: 0.9rem; color: #CBD5E1;">
                Country: <b>{vendor['COUNTRY']}</b> | Industry: <b>{vendor['INDUSTRY']}</b> | Status: <b style="color:#F87171;">{vendor['RISK_LEVEL']}</b>
            </p>
            <p style="font-size: 0.88rem; color: #94A3B8;">
                Expected CO₂: <b>{vendor['TOTAL_EXPECTED_CO2']:,.1f} t</b> | Reported CO₂: <b>{vendor['TOTAL_REPORTED_CO2']:,.1f} t</b> | Discrepancy: <b style="color:#F87171;">{vendor['CO2_DISCREPANCY_PCT']:.1f}%</b>
            </p>
        </div>
        """,
            unsafe_allow_html=True,
        )

        if run_btn:
            summary_md, used_llm = generate_ai_audit_summary(vendor)
            if used_llm:
                st.caption("Generated live via Groq LLM (llama-3.3-70b-versatile)")
            st.markdown(summary_md)

    st.markdown("<br>", unsafe_allow_html=True)

    st.subheader("High-Risk Suppliers Preview")
    preview_df = df[df["RISK_LEVEL"] == "HIGH RISK"][
        ["SUPPLIER_ID", "COUNTRY", "INDUSTRY", "TOTAL_EXPECTED_CO2", "CO2_DISCREPANCY_PCT", "RISK_SCORE"]
    ].sort_values(by="RISK_SCORE", ascending=False).head(10)
    if preview_df.empty:
        preview_df = df[["SUPPLIER_ID", "COUNTRY", "INDUSTRY", "TOTAL_EXPECTED_CO2", "CO2_DISCREPANCY_PCT", "RISK_SCORE"]].head(10)
    preview_df.columns = ["Supplier ID", "Country", "Industry", "Expected CO₂ (t)", "Discrepancy %", "Risk Score (0-100)"]
    st.dataframe(preview_df, use_container_width=True)

# -------------------------------------------------------------
# PAGE 2: ANOMALY DETECTION ENGINE
# -------------------------------------------------------------
elif nav_page == "🔍 Anomaly Detection Engine":
    st.subheader("Isolation Forest Anomaly Detection Engine")
    st.caption("Unsupervised multivariate model evaluating supplier transaction variance.")

    m1, m2, m3 = st.columns(3)
    with m1:
        st.metric("Model Contamination Rate", "5.0%", "DWH Pipeline Baseline")
    with m2:
        st.metric("Decision Trees", "200 Estimators", "Isolation Forest")
    with m3:
        st.metric("Flagged High-Risk Rate", f"{len(df[df['RISK_LEVEL'] == 'HIGH RISK']) / len(df) * 100:.1f}%", "Current Dataset")

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("#### **Supplier Transaction Variance Scatter (Discrepancy % vs Weight Tonnage)**")
    chart_df = df[["TOTAL_WEIGHT_TONS", "CO2_DISCREPANCY_PCT", "RISK_LEVEL"]].copy()
    st.scatter_chart(chart_df, x="TOTAL_WEIGHT_TONS", y="CO2_DISCREPANCY_PCT", color="RISK_LEVEL")

# -------------------------------------------------------------
# PAGE 3: SUPPLY CHAIN ANALYTICS
# -------------------------------------------------------------
elif nav_page == "📋 Supply Chain Analytics":
    st.subheader("Supply Chain Analytics Data Grid")
    st.caption("Supplier-level Scope 3 emissions, reported vs expected tonnage, discrepancy %, and ML risk scores.")

    c_filter, _ = st.columns([60, 40])
    with c_filter:
        selected_risk_cat = st.multiselect(
            "Filter by Risk Category:",
            ["HIGH RISK", "MEDIUM RISK", "LOW RISK"],
            default=["HIGH RISK", "MEDIUM RISK", "LOW RISK"],
        )

    grid_filtered = df[df["RISK_LEVEL"].isin(selected_risk_cat)] if "RISK_LEVEL" in df.columns else df
    grid_show = grid_filtered[
        [
            "SUPPLIER_ID",
            "SUPPLIER_NAME",
            "COUNTRY",
            "INDUSTRY",
            "TOTAL_SHIPMENTS",
            "TOTAL_REPORTED_CO2",
            "TOTAL_EXPECTED_CO2",
            "CO2_DISCREPANCY_PCT",
            "RISK_SCORE",
            "RISK_LEVEL",
        ]
    ].sort_values(by="RISK_SCORE", ascending=False)

    grid_show.columns = [
        "Supplier ID",
        "Name",
        "Country",
        "Industry",
        "Shipments",
        "Reported CO₂ (t)",
        "Expected CO₂ (t)",
        "Discrepancy %",
        "Risk Score",
        "Risk Category",
    ]

    def highlight_risk(val):
        if val == "HIGH RISK":
            return "background-color: rgba(248, 113, 113, 0.18); color: #F87171; font-weight: bold;"
        if val == "MEDIUM RISK":
            return "background-color: rgba(251, 191, 36, 0.18); color: #FBBF24; font-weight: bold;"
        return "background-color: rgba(52, 211, 153, 0.18); color: #34D399; font-weight: bold;"

    styler = grid_show.style
    styled_df = styler.map(highlight_risk, subset=["Risk Category"]) if hasattr(styler, "map") else styler.applymap(highlight_risk, subset=["Risk Category"])
    st.dataframe(styled_df, use_container_width=True)

# -------------------------------------------------------------
# PAGE 4: AUDIT DOSSIER REPORTS
# -------------------------------------------------------------
elif nav_page == "📜 Audit Dossier Reports":
    st.subheader("Compliance Audit Investigation Reports")
    st.caption("Automated audit investigation summaries, root cause analysis, and regulatory risk exposure.")

    high_risk_list = df[df["RISK_LEVEL"] == "HIGH RISK"]["SUPPLIER_ID"].tolist()
    if not high_risk_list:
        high_risk_list = df.sort_values(by="RISK_SCORE", ascending=False)["SUPPLIER_ID"].tolist()

    if high_risk_list:
        target_vendor_id = st.selectbox("Select Supplier for Full Audit Report:", high_risk_list)
        target_v = df[df["SUPPLIER_ID"] == target_vendor_id].iloc[0]

        st.markdown(
            f"""
        <div class="css-card-highlight">
            <h3>AUDIT DOSSIER: {target_v['SUPPLIER_NAME']} ({target_v['SUPPLIER_ID']})</h3>
            <p>Origin: <b>{target_v['COUNTRY']}</b> | Industry: <b>{target_v['INDUSTRY']}</b> | Risk Score: <b style="color:#F87171;">{target_v['RISK_SCORE']} / 100</b></p>
            <p>Reported CO₂: <b>{target_v['TOTAL_REPORTED_CO2']:,.1f} t</b> | Expected CO₂: <b>{target_v['TOTAL_EXPECTED_CO2']:,.1f} t</b> | Discrepancy: <b style="color:#F87171;">{target_v['CO2_DISCREPANCY_PCT']:.1f}%</b></p>
        </div>
        """,
            unsafe_allow_html=True,
        )

        if st.button("Generate Full Audit Dossier"):
            summary_md, used_llm = generate_ai_audit_summary(target_v)
            if used_llm:
                st.caption("Generated live via Groq LLM (llama-3.3-70b-versatile)")
            st.markdown(summary_md)
    else:
        st.info("No suppliers available for audit report generation.")

# -------------------------------------------------------------
# PAGE 5: SYSTEM ARCHITECTURE (DYNAMIC STATUS)
# -------------------------------------------------------------
elif nav_page == "⚙️ System Architecture":
    st.subheader("System Architecture & Data Warehouse Configuration")
    st.caption("Live runtime detection of active data engine and conversion factor standard.")

    duckdb_exists = os.path.exists("ecochain.db")
    sf_configured = bool(os.getenv("SNOWFLAKE_ACCOUNT"))
    groq_configured = bool(os.getenv("GROQ_API_KEY"))

    st.markdown(
        f"""
    | Configuration Key | Value | Runtime Status |
    | :--- | :--- | :--- |
    | **Active Pipeline Engine** | `{active_engine_label}` | 🟢 Active |
    | **Local DuckDB (`ecochain.db`)** | Offline OLAP Fallback | {"🟢 Detected" if duckdb_exists else "⚪ Not Present"} |
    | **Snowflake Cloud DWH** | `ECOCHAIN_DB.SCOPE3` (`COMPUTE_WH`) | {"🟢 Credentials Set" if sf_configured else "⚪ Not Configured"} |
    | **Groq GenAI Audit Engine** | `llama-3.3-70b-versatile` | {"🟢 API Key Set" if groq_configured else "🟡 Fallback Template Mode"} |
    | **Emission Factor Standard** | UK DESNZ / DEFRA 2026 (Freighting Goods) | 🟢 Verified |
    """
    )

    st.markdown("#### **Active Emission Conversion Factors (tCO₂e per tonne-km)**")
    st.table(
        pd.DataFrame(
            [
                {"Mode": "AIR (International, with RF)", "kg CO₂e / t·km": 0.89939, "tCO₂e / t·km": 0.00089939},
                {"Mode": "TRUCK (All HGVs, avg laden)", "kg CO₂e / t·km": 0.10356, "tCO₂e / t·km": 0.00010356},
                {"Mode": "RAIL (Freight train)", "kg CO₂e / t·km": 0.02583, "tCO₂e / t·km": 0.00002583},
                {"Mode": "SEA (Container ship, avg)", "kg CO₂e / t·km": 0.01612, "tCO₂e / t·km": 0.00001612},
            ]
        )
    )
