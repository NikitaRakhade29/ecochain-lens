import streamlit as st
import pandas as pd
import numpy as np
import requests
import os
import duckdb
import altair as alt
from sklearn.ensemble import IsolationForest
import snowflake.connector

# =============================================================
# CONFIG: single source of truth for factors, thresholds, model
# =============================================================
# Emission factors in tonnes CO2 per tonne-km (i.e. DEFRA kg CO2e/tonne-km / 1000).
# These MUST match generate_dataset.py, duckdb_fallback.py and snowflake_pipeline.py.
# TODO: verify each value against the current official DEFRA/DESNZ conversion-factor file
# and ideally load them from an emission_factors.csv (mode, factor, source, year).
EMISSION_FACTORS = {
    "AIR": 0.0005,
    "TRUCK": 0.000105,
    "RAIL": 0.00003,
    "SEA": 0.000012,
}

# Risk thresholds (defined once; tune on labelled data before real use)
HIGH_DISC_PCT = 40.0   # discrepancy % at/above which a supplier is HIGH RISK
MED_DISC_PCT = 20.0    # discrepancy % at/above which a supplier is MEDIUM RISK
HIGH_SCORE = 70
MED_SCORE = 40

# Isolation Forest settings
CONTAMINATION = 0.10
N_ESTIMATORS = 200
FEATURE_COLS = [
    "TOTAL_SHIPMENTS", "TOTAL_WEIGHT_TONS", "TOTAL_DISTANCE_KM",
    "TOTAL_EXPECTED_CO2", "TOTAL_REPORTED_CO2", "CO2_DISCREPANCY_PCT",
]

# Columns an uploaded file must contain (nothing is invented if they are missing)
REQUIRED_UPLOAD_COLUMNS = [
    "SUPPLIER_ID", "TRANSPORT_MODE", "WEIGHT_TONS", "DISTANCE_KM", "REPORTED_CO2_TONS"
]

# Page Configuration
st.set_page_config(
    page_title="EcoChain Lens — Scope 3 Carbon Audit Platform",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Human-crafted, premium dashboard styling
st.markdown("""
<style>
    :root {
        --bg: #f5f2eb;
        --panel: rgba(255,255,255,0.86);
        --panel-strong: #fffdf9;
        --ink: #1d232b;
        --muted: #68727d;
        --line: #e8e0d4;
        --olive: #2d6a4f;
        --olive-soft: #dfeee6;
        --gold: #c98d4d;
        --gold-soft: #f8ecdc;
        --red: #d9644a;
        --red-soft: #fde9e4;
        --shadow: 0 14px 34px rgba(24, 28, 30, 0.08);
    }

    .stApp {
        background: linear-gradient(180deg, #f6f2eb 0%, #f1f3ee 100%);
        color: var(--ink);
        font-family: 'Inter', 'Segoe UI', sans-serif;
    }

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1b1f24 0%, #171d22 100%) !important;
        border-right: 1px solid rgba(255,255,255,0.06);
        box-shadow: inset -1px 0 0 rgba(255,255,255,0.03);
    }

    [data-testid="stSidebar"] .css-1d391kg {
        padding-top: 1.25rem;
    }

    div.block-container {
        padding-top: 1.5rem;
        padding-bottom: 3rem;
        max-width: 1400px;
    }

    .brand-box {
        background: rgba(255,255,255,0.05);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 18px;
        padding: 14px 16px;
        margin-bottom: 14px;
    }

    .brand-name {
        color: #f6f2eb;
        font-size: 1.5rem;
        font-weight: 800;
        letter-spacing: -0.04em;
        display: flex;
        align-items: center;
        gap: 10px;
    }

    .brand-name .logo {
        width: 32px;
        height: 32px;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        border-radius: 10px;
        background: linear-gradient(135deg, #a9d9bc, #2d6a4f);
        box-shadow: 0 8px 18px rgba(45,106,79,0.35);
    }

    .sidebar-label {
        color: rgba(255,255,255,0.66);
        font-size: 0.72rem;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        margin-top: 8px;
        margin-bottom: 10px;
    }

    .glass-card,
    .css-card,
    .css-card-highlight {
        background: var(--panel);
        border: 1px solid var(--line);
        border-radius: 24px;
        padding: 1.25rem 1.35rem;
        margin-bottom: 1rem;
        box-shadow: var(--shadow);
        backdrop-filter: blur(6px);
    }

    .css-card-highlight {
        background: linear-gradient(145deg, #ffffff 0%, #f5f9f5 100%);
        border-color: rgba(45,106,79,0.25);
    }

    .chart-card {
        background: rgba(255,255,255,0.78);
        border: 1px solid #e9e1d7;
        border-radius: 22px;
        padding: 1rem 1.1rem 0.8rem 1.1rem;
        box-shadow: 0 12px 26px rgba(26, 30, 34, 0.05);
        margin-bottom: 1rem;
    }

    .kpi-title {
        color: var(--muted);
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.11em;
        text-transform: uppercase;
        margin-bottom: 8px;
    }

    .kpi-value {
        color: var(--ink);
        font-size: 2rem;
        font-weight: 800;
        letter-spacing: -0.04em;
        margin: 0 0 6px 0;
        line-height: 1.1;
    }

    .kpi-pastel-green,
    .kpi-pastel-red {
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: 0.02em;
        display: inline-block;
        padding: 5px 10px;
        border-radius: 999px;
    }

    .kpi-pastel-green {
        color: var(--olive);
        background: var(--olive-soft);
    }

    .kpi-pastel-red {
        color: var(--red);
        background: var(--red-soft);
    }

    .badge-high,
    .badge-medium,
    .badge-low {
        display: inline-flex;
        align-items: center;
        padding: 6px 12px;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 800;
        letter-spacing: 0.04em;
        text-transform: uppercase;
    }

    .badge-high {
        color: var(--red);
        background: var(--red-soft);
    }

    .badge-medium {
        color: #9c6d2a;
        background: var(--gold-soft);
    }

    .badge-low {
        color: var(--olive);
        background: var(--olive-soft);
    }

    .stButton > button {
        background: linear-gradient(135deg, #2d6a4f 0%, #5ca377 100%);
        color: white;
        font-weight: 700;
        border: none;
        border-radius: 12px;
        padding: 0.7rem 1.1rem;
        box-shadow: 0 10px 24px rgba(45,106,79,0.24);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }

    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 14px 28px rgba(45,106,79,0.24);
    }

    /* Light label colour only inside the dark sidebar; main-page labels stay dark */
    section[data-testid="stSidebar"] .stSelectbox label,
    section[data-testid="stSidebar"] .stRadio label,
    section[data-testid="stSidebar"] .stMultiselect label,
    section[data-testid="stSidebar"] .stFileUploader label {
        color: rgba(255,255,255,0.78) !important;
        font-weight: 600;
    }

    .stSelectbox > div,
    .stMultiselect > div,
    .stFileUploader > div {
        border-radius: 12px;
    }

    .stDataFrame {
        border-radius: 18px;
        overflow: hidden;
        border: 1px solid var(--line);
        box-shadow: var(--shadow);
    }

    .stMetric {
        background: var(--panel);
        border: 1px solid var(--line);
        border-radius: 18px;
        padding: 0.75rem 1rem;
        box-shadow: var(--shadow);
    }

    .stTabs [role="tablist"] {
        gap: 0.5rem;
    }

    .stTabs [role="tab"] {
        height: 42px;
        background: rgba(255,255,255,0.6);
        border: 1px solid var(--line);
        border-radius: 12px;
        padding: 0 1rem;
        color: var(--ink);
    }

    .stTabs [role="tab"][aria-selected="true"] {
        background: linear-gradient(135deg, #1f2c27, #2f4c45);
        color: #f2f2f2;
        border-color: transparent;
    }

    .stDeployButton {display:none !important;}
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# =============================================================
# SHARED CALCULATION HELPERS (used by every data path)
# =============================================================
def discrepancy_pct(expected, reported):
    """Percent by which reported CO2 is below expected (positive = under-reporting)."""
    return ((expected - reported) / expected.replace(0, np.nan) * 100).fillna(0)


def compute_risk_score(disc_pct, is_anomaly):
    """0-100 score: discrepancy-driven, +25 if the Isolation Forest flagged the supplier."""
    return min(100, max(12, int(disc_pct * 1.8 + (25 if is_anomaly else 0))))


def classify_risk(score, disc_pct, is_anomaly):
    if is_anomaly or score >= HIGH_SCORE or disc_pct >= HIGH_DISC_PCT:
        return "HIGH RISK"
    if score >= MED_SCORE or disc_pct >= MED_DISC_PCT:
        return "MEDIUM RISK"
    return "LOW RISK"


def apply_risk(df):
    """Adds RISK_SCORE and RISK_LEVEL using the single shared rule set.
    Expects CO2_DISCREPANCY_PCT and ANOMALY_SCORE (-1 = flagged) columns."""
    flagged = df["ANOMALY_SCORE"] == -1
    df["RISK_SCORE"] = [
        compute_risk_score(d, a) for d, a in zip(df["CO2_DISCREPANCY_PCT"], flagged)
    ]
    df["RISK_LEVEL"] = [
        classify_risk(s, d, a)
        for s, d, a in zip(df["RISK_SCORE"], df["CO2_DISCREPANCY_PCT"], flagged)
    ]
    return df


def run_isolation_forest(df, n_estimators=N_ESTIMATORS):
    features = df[FEATURE_COLS].fillna(0)
    model = IsolationForest(
        n_estimators=n_estimators, contamination=CONTAMINATION, random_state=42
    )
    df["ANOMALY_SCORE"] = model.fit_predict(features)
    return df


def badge_class(level):
    return {"HIGH RISK": "badge-high", "MEDIUM RISK": "badge-medium"}.get(level, "badge-low")


def flag_reasons(vendor):
    """Plain-language list of which rules actually triggered for this supplier."""
    reasons = []
    if vendor["CO2_DISCREPANCY_PCT"] >= HIGH_DISC_PCT:
        reasons.append(f"discrepancy ≥ {HIGH_DISC_PCT:.0f}% threshold")
    elif vendor["CO2_DISCREPANCY_PCT"] >= MED_DISC_PCT:
        reasons.append(f"discrepancy ≥ {MED_DISC_PCT:.0f}% threshold")
    if vendor["ANOMALY_SCORE"] == -1:
        reasons.append("flagged by the Isolation Forest model")
    if not reasons:
        reasons.append("risk score threshold")
    return ", ".join(reasons)


# REAL-TIME LIVE DATA STREAM (Open-Meteo API)
# NOTE: only the NO2 reading is real; weights, distances and shipment counts are random demo values.
@st.cache_data(ttl=5)
def fetch_realtime_maritime_ports():
    ports = [
        {"name": "Port of Shanghai", "country": "China", "lat": 31.23, "lon": 121.47},
        {"name": "Port of Rotterdam", "country": "Netherlands", "lat": 51.92, "lon": 4.47},
        {"name": "Port of Hamburg", "country": "Germany", "lat": 53.55, "lon": 9.99},
        {"name": "JNPT Port Mumbai", "country": "India", "lat": 18.95, "lon": 72.95},
        {"name": "Port of Los Angeles", "country": "USA", "lat": 33.74, "lon": -118.26},
        {"name": "Port of Singapore", "country": "Singapore", "lat": 1.35, "lon": 103.81},
        {"name": "Port of Busan", "country": "South Korea", "lat": 35.17, "lon": 129.07},
        {"name": "Port of Santos", "country": "Brazil", "lat": -23.96, "lon": -46.33}
    ]

    port_records = []
    for p in ports:
        try:
            url = f"https://air-quality-api.open-meteo.com/v1/air-quality?latitude={p['lat']}&longitude={p['lon']}&current=carbon_monoxide,nitrogen_dioxide,dust"
            res = requests.get(url, timeout=3)
            if res.status_code == 200:
                data = res.json().get("current", {})
                no2_val = data.get("nitrogen_dioxide", 20)

                est_weight = round(float(np.random.uniform(500, 3000)), 2)
                dist_km = round(float(np.random.uniform(1200, 8500)), 2)

                expected_co2 = round(est_weight * dist_km * EMISSION_FACTORS["SEA"], 2)
                discrepancy_factor = 0.25 if no2_val > 25 else float(np.random.choice([0.2, 0.95, 0.98]))
                reported_co2 = round(expected_co2 * discrepancy_factor, 2)

                port_records.append({
                    "SUPPLIER_ID": f"PORT-{p['name'].split()[-1].upper()}",
                    "SUPPLIER_NAME": f"Maritime Hub {p['name']}",
                    "COUNTRY": p["country"],
                    "INDUSTRY": "Maritime Shipping",
                    "TOTAL_SHIPMENTS": int(np.random.randint(40, 180)),
                    "TOTAL_WEIGHT_TONS": est_weight,
                    "TOTAL_DISTANCE_KM": dist_km,
                    "TOTAL_REPORTED_CO2": reported_co2,
                    "TOTAL_EXPECTED_CO2": expected_co2
                })
        except Exception:
            pass

    if port_records:
        df_live = pd.DataFrame(port_records)
        df_live["CO2_DISCREPANCY_PCT"] = discrepancy_pct(
            df_live["TOTAL_EXPECTED_CO2"], df_live["TOTAL_REPORTED_CO2"]
        )
        df_live = run_isolation_forest(df_live, n_estimators=50)
        df_live = apply_risk(df_live)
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

    # 1. Required columns: stop instead of inventing data
    missing = [c for c in REQUIRED_UPLOAD_COLUMNS if c not in df_raw.columns]
    if missing:
        raise ValueError(
            f"Missing required column(s): {', '.join(missing)}. "
            f"Required: {', '.join(REQUIRED_UPLOAD_COLUMNS)}."
        )

    # 2. Numeric columns must be valid numbers
    for col in ["WEIGHT_TONS", "DISTANCE_KM", "REPORTED_CO2_TONS"]:
        df_raw[col] = pd.to_numeric(df_raw[col], errors="coerce")
    bad_rows = df_raw[["WEIGHT_TONS", "DISTANCE_KM", "REPORTED_CO2_TONS"]].isna().any(axis=1).sum()
    if bad_rows:
        raise ValueError(
            f"{bad_rows} row(s) have missing or non-numeric WEIGHT_TONS, DISTANCE_KM or REPORTED_CO2_TONS."
        )

    # 3. Transport mode must be known: no silent fallback factor
    df_raw["TRANSPORT_MODE"] = df_raw["TRANSPORT_MODE"].astype(str).str.upper().str.strip()
    unknown_modes = sorted(set(df_raw["TRANSPORT_MODE"]) - set(EMISSION_FACTORS))
    if unknown_modes:
        raise ValueError(
            f"Unknown TRANSPORT_MODE value(s): {', '.join(unknown_modes)}. "
            f"Supported: {', '.join(EMISSION_FACTORS)}."
        )

    # 4. Expected CO2 = weight x distance x emission factor (per shipment, no rounding)
    df_raw["EXPECTED_CO2_TONS"] = (
        df_raw["WEIGHT_TONS"] * df_raw["DISTANCE_KM"] * df_raw["TRANSPORT_MODE"].map(EMISSION_FACTORS)
    )

    # Descriptive metadata only: safe to default (does not affect the calculation)
    if "SUPPLIER_NAME" not in df_raw.columns:
        df_raw["SUPPLIER_NAME"] = df_raw["SUPPLIER_ID"]
    if "COUNTRY" not in df_raw.columns:
        df_raw["COUNTRY"] = "Unknown"
    if "INDUSTRY" not in df_raw.columns:
        df_raw["INDUSTRY"] = "Unknown"

    agg_df = df_raw.groupby("SUPPLIER_ID").agg(
        SUPPLIER_NAME=("SUPPLIER_NAME", "first"),
        COUNTRY=("COUNTRY", "first"),
        INDUSTRY=("INDUSTRY", "first"),
        TOTAL_SHIPMENTS=("WEIGHT_TONS", "count"),
        TOTAL_WEIGHT_TONS=("WEIGHT_TONS", "sum"),
        TOTAL_DISTANCE_KM=("DISTANCE_KM", "sum"),
        TOTAL_REPORTED_CO2=("REPORTED_CO2_TONS", "sum"),
        TOTAL_EXPECTED_CO2=("EXPECTED_CO2_TONS", "sum")
    ).reset_index()

    agg_df["CO2_DISCREPANCY_PCT"] = discrepancy_pct(
        agg_df["TOTAL_EXPECTED_CO2"], agg_df["TOTAL_REPORTED_CO2"]
    )
    agg_df = run_isolation_forest(agg_df)
    agg_df = apply_risk(agg_df)
    return agg_df


# DEFAULT SNOWFLAKE / DUCKDB BASELINE LOADER
BASELINE_SQL = """
    SELECT
        a.SUPPLIER_ID, a.SUPPLIER_NAME, a.COUNTRY, a.INDUSTRY,
        a.TOTAL_SHIPMENTS, a.TOTAL_WEIGHT_TONS, a.TOTAL_DISTANCE_KM,
        a.TOTAL_REPORTED_CO2, a.TOTAL_EXPECTED_CO2,
        r.CO2_DISCREPANCY_PCT, r.RISK_LEVEL AS ML_FLAG
    FROM SUPPLIER_ANALYTICS a
    JOIN SUPPLIER_RISK_SCORES r ON a.SUPPLIER_ID = r.SUPPLIER_ID
"""


def baseline_backend_name():
    return "DuckDB (local)" if os.path.exists("ecochain.db") else "Snowflake"


@st.cache_data
def load_default_data():
    use_duckdb = os.path.exists("ecochain.db")
    if use_duckdb:
        conn = duckdb.connect("ecochain.db", read_only=True)
        df = conn.execute(BASELINE_SQL).fetchdf()
        conn.close()
    else:
        account = os.getenv("SNOWFLAKE_ACCOUNT", "")
        user = os.getenv("SNOWFLAKE_USER", "")
        password = os.getenv("SNOWFLAKE_PASSWORD", "")
        conn = snowflake.connector.connect(
            user=user, password=password, account=account,
            database="ECOCHAIN_DB", schema="SCOPE3", warehouse="COMPUTE_WH"
        )
        cursor = conn.cursor()
        df = cursor.execute(BASELINE_SQL).fetch_pandas_all()
        conn.close()

    # Reuse the model's flag from SUPPLIER_RISK_SCORES, then apply the same shared risk rules
    df["ANOMALY_SCORE"] = np.where(df["ML_FLAG"] == "HIGH_RISK_SUSPICIOUS", -1, 1)
    df = apply_risk(df)
    return df


# REAL BACKEND STATUS (replaces the old hardcoded "Connected" table)
@st.cache_data(ttl=60)
def check_backends():
    status = {
        "duckdb_file": os.path.exists("ecochain.db"),
        "duckdb_tables": False,
        "snowflake_configured": all(
            os.getenv(k) for k in ("SNOWFLAKE_ACCOUNT", "SNOWFLAKE_USER", "SNOWFLAKE_PASSWORD")
        ),
        "snowflake_connected": False,
        "snowflake_error": "",
    }
    if status["duckdb_file"]:
        try:
            conn = duckdb.connect("ecochain.db", read_only=True)
            tables = {t[0].upper() for t in conn.execute("SHOW TABLES").fetchall()}
            conn.close()
            status["duckdb_tables"] = {"SUPPLIER_ANALYTICS", "SUPPLIER_RISK_SCORES"}.issubset(tables)
        except Exception:
            pass
    if status["snowflake_configured"]:
        try:
            conn = snowflake.connector.connect(
                user=os.getenv("SNOWFLAKE_USER"),
                password=os.getenv("SNOWFLAKE_PASSWORD"),
                account=os.getenv("SNOWFLAKE_ACCOUNT"),
                database="ECOCHAIN_DB", schema="SCOPE3", warehouse="COMPUTE_WH",
                login_timeout=10, network_timeout=10,
            )
            conn.cursor().execute("SELECT 1")
            conn.close()
            status["snowflake_connected"] = True
        except Exception as e:
            status["snowflake_error"] = str(e)[:120]
    return status


# SIDEBAR NAVIGATION & PIPELINE SWITCHER
with st.sidebar:
    st.markdown("""
    <div class="brand-box">
        <div class="brand-name"><span class="logo">🌿</span> EcoChain Lens</div>
    </div>
    """, unsafe_allow_html=True)
    st.caption("Scope 3 Carbon Audit System")
    st.divider()

    st.markdown('<div class="sidebar-label">Data Source</div>', unsafe_allow_html=True)
    data_mode = st.selectbox(
        "Active Pipeline:",
        [
            "📤 Upload Custom File (CSV / Excel)",
            "🚢 Live Global Maritime Ports Stream (Demo)",
            "❄️ Snowflake / Big Data DWH (200,000 Records)"
        ]
    )

    if "Live Global Maritime" in data_mode:
        if st.button("🔄 Refresh Stream"):
            st.cache_data.clear()
            st.rerun()

    uploaded_file = None
    if "Upload Custom File" in data_mode:
        uploaded_file = st.file_uploader("Upload Supplier File", type=["csv", "xlsx", "xls"])

    st.divider()
    st.markdown('<div class="sidebar-label">Console Navigation</div>', unsafe_allow_html=True)
    nav_page = st.radio(
        "Navigation",
        [
            "📊 Executive Dashboard",
            "🔍 Anomaly Detection Engine",
            "📋 Supply Chain Analytics",
            "📜 Audit Dossier Reports",
            "⚙️ System Architecture"
        ],
        label_visibility="collapsed"
    )

# DATA ROUTER
show_landing = False
data_source_label = ""

if "Upload Custom File" in data_mode:
    if uploaded_file is not None:
        try:
            df = process_uploaded_file(uploaded_file)
            data_source_label = f"Uploaded File: {uploaded_file.name} ({len(df):,} Suppliers Parsed)"
        except Exception as e:
            st.error(f"Error parsing uploaded file: {e}")
            show_landing = True
            df = pd.DataFrame()
    else:
        show_landing = True
        data_source_label = "Awaiting File Upload"
        df = pd.DataFrame()

elif "Live Global Maritime" in data_mode:
    df_live = fetch_realtime_maritime_ports()
    if df_live is not None and not df_live.empty:
        df = df_live
        data_source_label = "Open-Meteo Port Stream (demo: weights/distances are simulated)"
    else:
        try:
            df = load_default_data()
            data_source_label = f"{baseline_backend_name()} Dataset (live stream unavailable)"
        except Exception:
            df = pd.DataFrame()
            data_source_label = "Live stream unavailable and no baseline dataset found"

else:
    try:
        df = load_default_data()
        data_source_label = f"{baseline_backend_name()} • Synthetic Dataset • 5% Injected Fraud"
    except Exception:
        df = pd.DataFrame()
        data_source_label = "Data Warehouse Offline"

# TOP BRAND HEADER
st.markdown("""
<div style="display: flex; align-items: center; justify-content: space-between; gap: 18px; margin-bottom: 12px; padding: 18px 18px 10px 18px; border: 1px solid #e8e0d4; border-radius: 22px; background: linear-gradient(135deg, rgba(255,255,255,0.9), rgba(245,247,242,0.7)); box-shadow: 0 12px 30px rgba(31, 33, 36, 0.05);">
    <div>
        <div style="font-size: 0.73rem; letter-spacing: 0.12em; text-transform: uppercase; color: #7a7f86; font-weight: 700; margin-bottom: 6px;">Climate visibility platform</div>
        <div style="font-size: 2.1rem; font-weight: 800; letter-spacing: -0.06em; color: #1f242a; display: flex; align-items: center; gap: 10px;">
            <span style="display:inline-flex; align-items:center; justify-content:center; width:36px; height:36px; border-radius:12px; background: linear-gradient(135deg, #daeeda, #92c7a3); box-shadow: inset 0 1px 0 rgba(255,255,255,0.8);">🌿</span>
            EcoChain Lens
        </div>
    </div>
    <div style="padding: 10px 14px; border-radius: 999px; background: #edf7f0; border: 1px solid rgba(45,106,79,0.12); color: #2d6a4f; font-weight: 700; font-size: 0.78rem; letter-spacing: 0.03em;">
        Active Pipeline: {data_source_label}
    </div>
</div>
""".format(data_source_label=data_source_label), unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# DISPLAY LANDING INGESTION VIEW IF IN UPLOAD MODE BEFORE FILE SELECTION
if show_landing:
    st.markdown(f"""
    <div style="background: #1E293B; border: 1px dashed #34D399; border-radius: 14px; padding: 40px; text-align: center; margin: 20px 0;">
        <h2 style="color: #34D399; margin-bottom: 10px;">📁 Scope 3 Data Ingestion Console</h2>
        <p style="color: #94A3B8; font-size: 1.05rem; max-width: 700px; margin: 0 auto 25px auto;">
            Please upload a <b>CSV or Excel (.xlsx) file</b> from the sidebar uploader to run
            <b>emission-factor calculations</b> and <b>Isolation Forest anomaly detection</b>.
        </p>
        <div style="display: flex; justify-content: center; gap: 20px; color: #CBD5E1; font-size: 0.9rem; flex-wrap: wrap;">
            <div>⚡ <b>Supported Formats:</b> CSV (.csv), Excel (.xlsx, .xls)</div>
            <div>⚡ <b>Required Fields:</b> {", ".join(REQUIRED_UPLOAD_COLUMNS)}</div>
            <div>⚡ <b>Transport modes:</b> {", ".join(EMISSION_FACTORS)}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.info("💡 **Quick Start**: Upload `validation_test_dataset.csv` from your project folder to launch analysis.")
    st.stop()

# SAFE EMPTY DATAFRAME CHECK
if df.empty:
    st.warning("⚠️ No data available in the active pipeline. Please select a pipeline or upload a file.")
    st.stop()

# -------------------------------------------------------------
# PAGE 1: EXECUTIVE DASHBOARD
# -------------------------------------------------------------
if nav_page == "📊 Executive Dashboard":

    col1, col2, col3, col4 = st.columns(4)

    total_shipments_val = int(df['TOTAL_SHIPMENTS'].sum())
    total_co2_val = float(df['TOTAL_EXPECTED_CO2'].sum())
    high_risk_cnt = len(df[df['RISK_LEVEL'] == 'HIGH RISK'])
    verified_cnt = len(df) - high_risk_cnt

    with col1:
        st.markdown(f"""
        <div class="css-card">
            <div class="kpi-title">Processed Shipments</div>
            <div class="kpi-value">{total_shipments_val:,}</div>
            <div class="kpi-pastel-green">↗ {len(df):,} Suppliers Evaluated</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="css-card">
            <div class="kpi-title">Total Scope 3 CO₂</div>
            <div class="kpi-value">{total_co2_val:,.0f} t</div>
            <div class="kpi-pastel-green">↘ Expected (weight × distance × factor)</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div class="css-card">
            <div class="kpi-title">High-Risk Suppliers</div>
            <div class="kpi-value" style="color:#d9644a;">{high_risk_cnt:,}</div>
            <div class="kpi-pastel-red">▲ Isolation Forest + {HIGH_DISC_PCT:.0f}% Rule</div>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown(f"""
        <div class="css-card">
            <div class="kpi-title">Not High-Risk</div>
            <div class="kpi-value" style="color:#2d6a4f;">{verified_cnt:,}</div>
            <div class="kpi-pastel-green">✓ Below high-risk thresholds ({round(verified_cnt/len(df)*100,1)}%)</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("""
        <div class="chart-card">
            <div style="margin-bottom: 6px;"><h3 style="margin:0; color:#1d232b;">CO₂ Emissions by Industry Sector</h3></div>
            <div style="color:#68727d; font-size: 0.82rem; margin-bottom: 10px;">Reported vs expected emissions by supplier industry sector.</div>
        </div>
        """, unsafe_allow_html=True)
        ind_data = df.groupby("INDUSTRY")[["TOTAL_REPORTED_CO2", "TOTAL_EXPECTED_CO2"]].sum().reset_index()
        ind_data = ind_data.sort_values("TOTAL_EXPECTED_CO2", ascending=False)
        ind_long = ind_data.melt(
            id_vars=["INDUSTRY"],
            value_vars=["TOTAL_REPORTED_CO2", "TOTAL_EXPECTED_CO2"],
            var_name="Metric",
            value_name="CO2_Tons"
        )
        ind_long["Metric"] = ind_long["Metric"].str.replace("TOTAL_", "").str.replace("_CO2", " CO₂", regex=False)

        sector_chart = alt.Chart(ind_long).mark_bar().encode(
            x=alt.X("CO2_Tons:Q", title="CO₂ Tons", axis=alt.Axis(format='~s')),
            y=alt.Y("INDUSTRY:N", sort='-x', title=None),
            color=alt.Color("Metric:N", title="Metric",
                            scale=alt.Scale(domain=["REPORTED CO₂", "EXPECTED CO₂"], range=["#8cb5ff", "#2d6a4f"])),
            tooltip=["INDUSTRY:N", "Metric:N", alt.Tooltip("CO2_Tons:Q", format=',.0f')]
        ).properties(height=320, width=520).interactive()
        st.altair_chart(sector_chart, use_container_width=True)

    with c2:
        high_by_country = df[df['RISK_LEVEL'] == 'HIGH RISK'].groupby("COUNTRY").size().reset_index(name='High_Risk_Count')
        chart_title = "Flagged Supplier Risk by Country"
        chart_sub = "Number of high-risk suppliers grouped by origin country."
        if high_by_country.empty:
            country_data = df.groupby("COUNTRY").size().reset_index(name='High_Risk_Count')
            chart_title = "Suppliers by Country"
            chart_sub = "No high-risk suppliers found, showing all suppliers per country instead."
        else:
            country_data = high_by_country
        st.markdown(f"""
        <div class="chart-card">
            <div style="margin-bottom: 6px;"><h3 style="margin:0; color:#1d232b;">{chart_title}</h3></div>
            <div style="color:#68727d; font-size: 0.82rem; margin-bottom: 10px;">{chart_sub}</div>
        </div>
        """, unsafe_allow_html=True)
        country_data = country_data.sort_values('High_Risk_Count', ascending=False)

        country_chart = alt.Chart(country_data).mark_bar(color="#d9644a").encode(
            x=alt.X("High_Risk_Count:Q", title="Suppliers", axis=alt.Axis(format='~s')),
            y=alt.Y("COUNTRY:N", sort='-x', title=None),
            tooltip=["COUNTRY:N", "High_Risk_Count:Q"]
        ).properties(height=320, width=430).interactive()
        st.altair_chart(country_chart, use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # EXECUTIVE AUDIT DOSSIER PANEL
    st.subheader("Supplier Audit Dossier")
    st.caption("Rule-based evaluation and risk summary for flagged suppliers.")

    ai_col1, ai_col2 = st.columns([40, 60])

    high_risk_vendors = df[df['RISK_LEVEL'] == 'HIGH RISK']
    if high_risk_vendors.empty:
        high_risk_vendors = df.sort_values(by="RISK_SCORE", ascending=False).head(5)

    with ai_col1:
        selected_sup = st.selectbox("Select supplier to audit:", high_risk_vendors["SUPPLIER_ID"].tolist())
        run_btn = st.button("Generate Audit Analysis")

    with ai_col2:
        vendor = df[df["SUPPLIER_ID"] == selected_sup].iloc[0]

        st.markdown(f"""
        <div class="css-card-highlight">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <b style="color: #2d6a4f;">RISK DOSSIER: {vendor['SUPPLIER_ID']}</b>
                <span class="{badge_class(vendor['RISK_LEVEL'])}">FINAL RISK SCORE: {vendor['RISK_SCORE']} / 100</span>
            </div>
            <p style="margin-top: 8px; font-size: 0.9rem; color: #1d232b;">
                Country: <b>{vendor['COUNTRY']}</b> | Industry: <b>{vendor['INDUSTRY']}</b> | Status: <b style="color:#d9644a;">{vendor['RISK_LEVEL']}</b>
            </p>
            <p style="font-size: 0.88rem; color: #68727d;">
                Expected CO₂: <b>{vendor['TOTAL_EXPECTED_CO2']:,.1f} t</b> | Reported CO₂: <b>{vendor['TOTAL_REPORTED_CO2']:,.1f} t</b> | Discrepancy: <b style="color:#d9644a;">{vendor['CO2_DISCREPANCY_PCT']:.1f}%</b>
            </p>
        </div>
        """, unsafe_allow_html=True)

        if run_btn:
            st.markdown(f"""
            #### **Automated Audit Findings**
            • **Under-Reporting**: Reported emissions are **{vendor['CO2_DISCREPANCY_PCT']:.1f}% lower** than expected from the emission-factor model.
            • **Flag basis**: {flag_reasons(vendor)}.
            • **Caveat**: Expected values use one average factor per transport mode, so this is a prompt for review, not proof of misreporting.

            #### **Recommended Audit Actions**
            • Request official fuel purchase receipts and bill of lading documents.
            • Initiate an independent third-party carbon verification review.
            • Flag vendor disclosure status for quarterly compliance audit.
            """)

    st.markdown("<br>", unsafe_allow_html=True)

    st.subheader("High-Risk Suppliers Preview")
    preview_df = df[df['RISK_LEVEL'] == 'HIGH RISK'][["SUPPLIER_ID", "COUNTRY", "INDUSTRY", "TOTAL_EXPECTED_CO2", "RISK_SCORE"]].head(5)
    if preview_df.empty:
        preview_df = df[["SUPPLIER_ID", "COUNTRY", "INDUSTRY", "TOTAL_EXPECTED_CO2", "RISK_SCORE"]].head(5)
    preview_df.columns = ["Supplier ID", "Country", "Industry", "Expected CO₂ (t)", "Risk Score (0-100)"]
    st.dataframe(preview_df, use_container_width=True)

# -------------------------------------------------------------
# PAGE 2: ANOMALY DETECTION ENGINE
# -------------------------------------------------------------
elif nav_page == "🔍 Anomaly Detection Engine":
    st.subheader("Isolation Forest Anomaly Detection Engine")
    st.caption(f"Unsupervised multivariate model evaluating supplier variance across {len(FEATURE_COLS)} features.")

    m1, m2, m3 = st.columns(3)
    with m1:
        st.metric("Model Contamination Rate", f"{CONTAMINATION*100:.1f}%", "Expected Outliers")
    with m2:
        st.metric("Decision Trees", f"{N_ESTIMATORS} Estimators", "Isolation Forest Base")
    with m3:
        st.metric("Feature Matrix Dimension", f"{len(FEATURE_COLS)} Variables", "Multivariate Vector")

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown("""
    <div class="chart-card" style="margin-top: 12px;">
        <div style="margin-bottom: 6px;"><h3 style="margin:0; color:#1d232b;">Supplier Transaction Variance Scatter</h3></div>
        <div style="color:#68727d; font-size: 0.82rem; margin-bottom: 10px;">Discrepancy % vs weight tonnage for each supplier risk profile.</div>
    </div>
    """, unsafe_allow_html=True)
    chart_df = df[["TOTAL_WEIGHT_TONS", "CO2_DISCREPANCY_PCT", "RISK_LEVEL"]].copy()
    chart_df = chart_df.dropna()

    scatter_chart = alt.Chart(chart_df).mark_circle(size=110, opacity=0.8).encode(
        x=alt.X("TOTAL_WEIGHT_TONS:Q", title="Weight Tons", scale=alt.Scale(zero=False)),
        y=alt.Y("CO2_DISCREPANCY_PCT:Q", title="Discrepancy %", scale=alt.Scale(zero=False)),
        color=alt.Color(
            "RISK_LEVEL:N",
            title="Risk Level",
            scale=alt.Scale(
                domain=["LOW RISK", "MEDIUM RISK", "HIGH RISK"],
                range=["#2d6a4f", "#c98d4d", "#d9644a"]
            )
        ),
        tooltip=["TOTAL_WEIGHT_TONS:Q", "CO2_DISCREPANCY_PCT:Q", "RISK_LEVEL:N"]
    ).properties(height=420).interactive()

    st.altair_chart(scatter_chart, use_container_width=True)

# -------------------------------------------------------------
# PAGE 3: SUPPLY CHAIN ANALYTICS
# -------------------------------------------------------------
elif nav_page == "📋 Supply Chain Analytics":
    st.subheader("Supply Chain Analytics Data Grid")
    st.caption("Supplier-level Scope 3 emissions, reported vs expected tonnage, discrepancy %, and risk scores.")

    c_filter, c_blank = st.columns([60, 40])
    with c_filter:
        selected_risk_cat = st.multiselect("Filter by Risk Category:", ["HIGH RISK", "MEDIUM RISK", "LOW RISK"], default=["HIGH RISK", "MEDIUM RISK", "LOW RISK"])

    grid_filtered = df[df["RISK_LEVEL"].isin(selected_risk_cat)] if "RISK_LEVEL" in df.columns else df

    grid_show = grid_filtered[[
        "SUPPLIER_ID", "SUPPLIER_NAME", "COUNTRY", "INDUSTRY",
        "TOTAL_SHIPMENTS", "TOTAL_REPORTED_CO2", "TOTAL_EXPECTED_CO2",
        "CO2_DISCREPANCY_PCT", "RISK_SCORE", "RISK_LEVEL"
    ]].sort_values(by="RISK_SCORE", ascending=False)

    grid_show.columns = [
        "Supplier ID", "Name", "Country", "Industry",
        "Shipments", "Reported CO₂ (t)", "Expected CO₂ (t)",
        "Discrepancy %", "Risk Score", "Risk Category"
    ]

    styler = grid_show.style
    def highlight_risk(val):
        if val == "HIGH RISK":
            return 'background-color: rgba(217, 100, 74, 0.18); color: #d9644a; font-weight: bold;'
        elif val == "MEDIUM RISK":
            return 'background-color: rgba(201, 141, 77, 0.18); color: #9c6d2a; font-weight: bold;'
        else:
            return 'background-color: rgba(45, 106, 79, 0.18); color: #2d6a4f; font-weight: bold;'

    if hasattr(styler, "map"):
        styled_df = styler.map(highlight_risk, subset=["Risk Category"])
    else:
        styled_df = styler.applymap(highlight_risk, subset=["Risk Category"])

    st.dataframe(styled_df, use_container_width=True)

# -------------------------------------------------------------
# PAGE 4: AUDIT DOSSIER REPORTS
# -------------------------------------------------------------
elif nav_page == "📜 Audit Dossier Reports":
    st.subheader("Compliance Audit Investigation Reports")
    st.caption("Rule-based audit summaries and suggested follow-up actions for flagged suppliers.")

    high_risk_list = df[df['RISK_LEVEL'] == 'HIGH RISK']["SUPPLIER_ID"].tolist() if "RISK_LEVEL" in df.columns else []
    if not high_risk_list:
        high_risk_list = df.sort_values(by="RISK_SCORE", ascending=False)["SUPPLIER_ID"].tolist()

    if high_risk_list:
        target_vendor_id = st.selectbox("Select Supplier for Full Audit Report:", high_risk_list)
        matched_df = df[df["SUPPLIER_ID"] == target_vendor_id]
        if not matched_df.empty:
            target_v = matched_df.iloc[0]

            st.markdown(f"""
            <div class="css-card-highlight">
                <h3>AUDIT DOSSIER: {target_v['SUPPLIER_NAME']} ({target_v['SUPPLIER_ID']})</h3>
                <p>Origin: <b>{target_v['COUNTRY']}</b> | Industry: <b>{target_v['INDUSTRY']}</b> | Risk Score: <b style="color:#d9644a;">{target_v['RISK_SCORE']} / 100</b></p>
                <p>Reported CO₂: <b>{target_v['TOTAL_REPORTED_CO2']:,.1f} t</b> | Expected CO₂: <b>{target_v['TOTAL_EXPECTED_CO2']:,.1f} t</b> | Discrepancy: <b style="color:#d9644a;">{target_v['CO2_DISCREPANCY_PCT']:.1f}%</b></p>
            </div>
            """, unsafe_allow_html=True)

            if st.button("Generate Full Audit Dossier"):
                st.markdown(f"""
                ### 📋 **Executive Compliance Dossier**
                - **Subject**: {target_v['SUPPLIER_NAME']} ({target_v['SUPPLIER_ID']})
                - **Risk Level**: {target_v['RISK_LEVEL']} ({target_v['RISK_SCORE']}/100)
                - **Root Cause (to verify)**: Self-reported carbon footprint is **{target_v['CO2_DISCREPANCY_PCT']:.1f}% lower** than the emission-factor model baseline. Flag basis: {flag_reasons(target_v)}.
                - **Regulatory Note**: If this supplier's data feeds regulatory declarations (e.g. EU CBAM), unverified figures may carry compliance risk. Confirm with a qualified professional.
                - **Suggested Actions**: Request third-party fuel purchase logs, hold automated certification approvals pending review, and schedule a Tier-1 audit.
                """)
    else:
        st.info("No suppliers available for audit report generation.")

# -------------------------------------------------------------
# PAGE 5: SYSTEM ARCHITECTURE
# -------------------------------------------------------------
elif nav_page == "⚙️ System Architecture":
    st.subheader("System Architecture & Data Warehouse Configuration")
    st.caption("Live backend status (checked on page load) and configuration.")

    stt = check_backends()

    def mark(ok):
        return "🟢 OK" if ok else "🔴 Not available"

    if stt["snowflake_configured"]:
        sf_status = mark(stt["snowflake_connected"])
        if stt["snowflake_error"]:
            sf_status += f" — {stt['snowflake_error']}"
    else:
        sf_status = "⚪ Not configured (no SNOWFLAKE_* environment variables)"

    st.markdown(f"""
    | Component | Detail | Status |
    | :--- | :--- | :--- |
    | **Local DuckDB file** | `ecochain.db` | {mark(stt['duckdb_file'])} |
    | **DuckDB tables** | `SUPPLIER_ANALYTICS`, `SUPPLIER_RISK_SCORES` | {mark(stt['duckdb_tables'])} |
    | **Snowflake connection** | `ECOCHAIN_DB.SCOPE3` via `COMPUTE_WH` | {sf_status} |
    | **Active baseline backend** | Used by the "Snowflake / Big Data DWH" mode | {baseline_backend_name()} |
    """)

    st.markdown("#### Active model configuration")
    st.markdown(f"""
    | Setting | Value |
    | :--- | :--- |
    | Emission factors (t CO₂ per tonne-km) | {", ".join(f"{k}: {v}" for k, v in EMISSION_FACTORS.items())} |
    | High-risk discrepancy threshold | {HIGH_DISC_PCT:.0f}% |
    | Medium-risk discrepancy threshold | {MED_DISC_PCT:.0f}% |
    | Isolation Forest | {N_ESTIMATORS} trees, contamination {CONTAMINATION*100:.0f}% |
    """)
    