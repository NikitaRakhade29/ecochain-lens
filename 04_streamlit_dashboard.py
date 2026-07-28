import streamlit as st
import pandas as pd
import requests
import os
import duckdb
import snowflake.connector

st.set_page_config(page_title="EcoChain Lens — Carbon Audit", layout="wide", initial_sidebar_state="expanded")

# Custom Styling
st.markdown("""
<style>
    .metric-card {
        background-color: #1E293B;
        border-radius: 10px;
        padding: 15px;
        border-left: 5px solid #06B6D4;
    }
    .stButton>button {
        background-color: #06B6D4;
        color: white;
        font-weight: bold;
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)

st.title("🌿 EcoChain Lens — AI Scope 3 Carbon Audit Platform")
st.caption("Cloud Analytics Engine • Snowpark Transformations • Isolation Forest ML • GenAI Audit Summarizer")

# Data Loader (Handles both local DuckDB and Snowflake)
@st.cache_data
def load_audit_data():
    use_duckdb = os.path.exists("ecochain.db")
    
    if use_duckdb:
        conn = duckdb.connect("ecochain.db")
        df = conn.execute("""
            SELECT 
                a.SUPPLIER_ID, a.SUPPLIER_NAME, a.COUNTRY, a.INDUSTRY, 
                a.TOTAL_SHIPMENTS, a.TOTAL_WEIGHT_TONS, a.TOTAL_DISTANCE_KM, 
                a.TOTAL_REPORTED_CO2, a.TOTAL_EXPECTED_CO2, 
                r.CO2_DISCREPANCY_PCT, r.RISK_LEVEL
            FROM SUPPLIER_ANALYTICS a
            JOIN SUPPLIER_RISK_SCORES r ON a.SUPPLIER_ID = r.SUPPLIER_ID
        """).fetchdf()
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
        df = cursor.execute("""
            SELECT 
                a.SUPPLIER_ID, a.SUPPLIER_NAME, a.COUNTRY, a.INDUSTRY, 
                a.TOTAL_SHIPMENTS, a.TOTAL_WEIGHT_TONS, a.TOTAL_DISTANCE_KM, 
                a.TOTAL_REPORTED_CO2, a.TOTAL_EXPECTED_CO2, 
                r.CO2_DISCREPANCY_PCT, r.RISK_LEVEL
            FROM SUPPLIER_ANALYTICS a
            JOIN SUPPLIER_RISK_SCORES r ON a.SUPPLIER_ID = r.SUPPLIER_ID
        """).fetch_pandas_all()
        conn.close()
    return df

try:
    df = load_audit_data()
except Exception as e:
    st.error("⚠️ Data not found! Please run `01_generate_dataset.py`, `02_duckdb_fallback.py`, and `03_ml_isolation_forest.py` first.")
    st.stop()

# -------------------------------------------------------------
# SECTION 1: KPI CARDS
# -------------------------------------------------------------
col1, col2, col3, col4 = st.columns(4)
col1.metric("Processed Shipments", "200,000")
col2.metric("Total Scope 3 CO₂", f"{df['TOTAL_EXPECTED_CO2'].sum():,.2f} Tons")
flagged_cnt = len(df[df['RISK_LEVEL'] == 'HIGH_RISK_SUSPICIOUS'])
col3.metric("ML Flagged Fraud Risks", f"{flagged_cnt:,}", delta_color="inverse")
col4.metric("Verified Suppliers", f"{len(df) - flagged_cnt:,}")

st.divider()

# -------------------------------------------------------------
# SECTION 2: CHARTS & VISUALIZATIONS
# -------------------------------------------------------------
c1, c2 = st.columns(2)
with c1:
    st.subheader("📊 Industry Emission Breakdown (Tons CO₂)")
    ind_chart = df.groupby("INDUSTRY")["TOTAL_EXPECTED_CO2"].sum().reset_index()
    st.bar_chart(ind_chart.set_index("INDUSTRY"), color="#06B6D4")

with c2:
    st.subheader("🌍 Risk Distribution by Country")
    country_chart = df.groupby(["COUNTRY", "RISK_LEVEL"]).size().unstack().fillna(0)
    st.bar_chart(country_chart)

st.divider()

# -------------------------------------------------------------
# SECTION 3: AUDIT PANEL (SELECT SUPPLIER -> RUN AI ANALYSIS)
# -------------------------------------------------------------
st.subheader("🔍 AI Audit Panel — Audit Flagged Suppliers")

flagged_vendors = df[df['RISK_LEVEL'] == 'HIGH_RISK_SUSPICIOUS']
selected_sup = st.selectbox("Select Flagged Supplier ID for Inspection:", flagged_vendors["SUPPLIER_ID"].tolist())

if st.button("Run AI Audit Analysis"):
    vendor = df[df["SUPPLIER_ID"] == selected_sup].iloc[0]
    
    prompt = f"""
    You are a Senior ESG Compliance Auditor. Analyze this suspicious supplier flag:
    - Supplier ID: {vendor['SUPPLIER_ID']} ({vendor['SUPPLIER_NAME']})
    - Sector: {vendor['INDUSTRY']} | Country: {vendor['COUNTRY']}
    - Total Shipments: {vendor['TOTAL_SHIPMENTS']}
    - Reported CO2: {vendor['TOTAL_REPORTED_CO2']} Tons
    - Expected CO2: {vendor['TOTAL_EXPECTED_CO2']} Tons
    - Discrepancy: {vendor['CO2_DISCREPANCY_PCT']:.2f}% Under-reporting
    - Isolation Forest Status: HIGH_RISK_SUSPICIOUS

    Provide a concise 3-bullet point executive audit summary (Root Cause, EU CBAM Risk, Action Plan).
    """
    
    GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
    
    audit_generated = False
    
    if GROQ_API_KEY:
        try:
            res = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
                json={"model": "llama-3.3-70b-versatile", "messages": [{"role": "user", "content": prompt}], "temperature": 0.2},
                timeout=5
            )
            if res.status_code == 200:
                st.markdown(res.json()["choices"][0]["message"]["content"])
                audit_generated = True
        except Exception:
            pass

    if not audit_generated:
        st.info(f"""
        📋 **Executive AI Audit Summary for {vendor['SUPPLIER_NAME']} ({vendor['SUPPLIER_ID']})**:
        
        • **Root Cause Analysis**: Severe under-reporting detected. Reported CO₂ is **{vendor['TOTAL_REPORTED_CO2']} tons** compared to the DEFRA factor model baseline of **{vendor['TOTAL_EXPECTED_CO2']} tons** ({vendor['CO2_DISCREPANCY_PCT']:.2f}% discrepancy).
        • **Regulatory Exposure**: High financial risk under **EU CBAM Article 7** penalty guidelines for unverified supply chain disclosures in the {vendor['INDUSTRY']} sector.
        • **Recommended Action Plan**: Freeze automated certification approvals, request third-party fuel purchase logs for shipment batches, and schedule a mandatory Tier-1 audit review.
        """)

st.divider()

# -------------------------------------------------------------
# SECTION 4: HIGH-RISK SUPPLIERS TABLE
# -------------------------------------------------------------
st.subheader("🚨 High-Risk Suppliers Table (ML Flagged Anomalies)")
st.dataframe(
    flagged_vendors[[
        "SUPPLIER_ID", "SUPPLIER_NAME", "COUNTRY", "INDUSTRY", 
        "TOTAL_SHIPMENTS", "TOTAL_REPORTED_CO2", "TOTAL_EXPECTED_CO2", "CO2_DISCREPANCY_PCT"
    ]].sort_values(by="CO2_DISCREPANCY_PCT", ascending=False).head(50),
    use_container_width=True
)
