"""EcoChain Lens - find suppliers that report less CO2 than their shipments should produce."""
import io
import os
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

import audit_text
from factors import (
    FACTOR_DESCRIPTIONS,
    FACTOR_SOURCE,
    FACTOR_YEAR,
    FACTORS,
    FACTORS_KG_PER_TKM,
    FACTORS_VERIFIED,
    MODES,
)
from risk_engine import (
    HIGH_SCORE,
    MEDIUM_SCORE,
    REQUIRED_COLUMNS,
    SCORE_PER_PCT,
    TOLERANCE_PCT,
    UploadError,
    process_shipments,
)

BASE = Path(__file__).resolve().parent
DB_PATH = BASE / "ecochain.db"
SAMPLE_PATH = BASE / "validation_test_dataset.csv"

RISK_LABEL = {"HIGH": "🔴 High", "MEDIUM": "🟠 Medium", "LOW": "🟢 Low"}
RISK_COLOR = {"HIGH": "#F87171", "MEDIUM": "#FBBF24", "LOW": "#34D399"}
SRC_SAMPLE = "Sample data (100 suppliers)"
SRC_UPLOAD = "Upload my own file"
SRC_WAREHOUSE = "Warehouse (200,000 shipments)"

st.set_page_config(page_title="EcoChain Lens", page_icon="🌿", layout="wide")


# ------------------------------------------------------------------ data loading
@st.cache_data(show_spinner=False)
def load_sample() -> pd.DataFrame:
    return process_shipments(pd.read_csv(SAMPLE_PATH))


@st.cache_data(show_spinner="Analysing your file ...")
def load_upload(name: str, data: bytes) -> pd.DataFrame:
    if name.lower().endswith((".xlsx", ".xls")):
        raw = pd.read_excel(io.BytesIO(data))
    else:
        raw = pd.read_csv(io.BytesIO(data))
    return process_shipments(raw)


@st.cache_data(show_spinner="Reading the warehouse ...")
def load_warehouse() -> tuple[pd.DataFrame, str]:
    query = """
        SELECT a.*, r.CO2_DISCREPANCY_PCT, r.ML_FLAG, r.RISK_SCORE, r.RISK_LEVEL
        FROM SUPPLIER_ANALYTICS a
        JOIN SUPPLIER_RISK_SCORES r ON a.SUPPLIER_ID = r.SUPPLIER_ID
    """
    if DB_PATH.exists():
        import duckdb
        conn = duckdb.connect(str(DB_PATH), read_only=True)
        df = conn.execute(query).fetchdf()
        conn.close()
        return df, "Local DuckDB"
    else:
        import snowflake.connector
        account = os.getenv("SNOWFLAKE_ACCOUNT", "")
        account = account.replace("https://", "").replace("http://", "").split(".snowflakecomputing.com")[0].strip("/")
        conn = snowflake.connector.connect(
            user=os.getenv("SNOWFLAKE_USER", ""),
            password=os.getenv("SNOWFLAKE_PASSWORD", ""),
            account=account,
            database="ECOCHAIN_DB",
            schema="SCOPE3",
            warehouse="COMPUTE_WH",
        )
        df = conn.cursor().execute(query).fetch_pandas_all()
        conn.close()
        return df, "Snowflake"


@st.cache_data(ttl=600, show_spinner=False)
def fetch_port_no2() -> pd.DataFrame | None:
    """Live air-quality context for big ports (Open-Meteo). Display only - never used for scoring."""
    import requests
    ports = [
        ("Shanghai", 31.23, 121.47),
        ("Rotterdam", 51.92, 4.47),
        ("Singapore", 1.35, 103.81),
        ("Los Angeles", 33.74, -118.26),
        ("Mumbai (JNPT)", 18.95, 72.95),
        ("Santos", -23.96, -46.33),
    ]
    rows = []
    for name, lat, lon in ports:
        try:
            r = requests.get(
                "https://air-quality-api.open-meteo.com/v1/air-quality",
                params={"latitude": lat, "longitude": lon, "current": "nitrogen_dioxide"},
                timeout=4,
            )
            if r.status_code == 200:
                rows.append({"Port": name, "NO₂ (µg/m³)": r.json().get("current", {}).get("nitrogen_dioxide")})
        except Exception:
            pass
    return pd.DataFrame(rows) if rows else None


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("## 🌿 EcoChain Lens")
    st.caption("Spot suppliers whose reported CO₂ looks too low.")
    source = st.selectbox(
        "1 · Choose your data",
        [SRC_SAMPLE, SRC_UPLOAD, SRC_WAREHOUSE],
        help="Start with the sample. Upload your own shipment file when you are ready.",
    )
    upload = None
    if source == SRC_UPLOAD:
        upload = st.file_uploader("CSV or Excel file", type=["csv", "xlsx", "xls"])
        st.caption("Required columns: " + ", ".join(REQUIRED_COLUMNS))
    st.divider()
    page = st.radio("2 · Go to", ["Overview", "Suppliers", "How it works"], key="page")

# ------------------------------------------------------------------ pick the data
df, source_note, engine_note = pd.DataFrame(), "", ""
try:
    if source == SRC_SAMPLE:
        df = load_sample()
        source_note = "Sample data: 100 synthetic suppliers (10 planted under-reporters)"
    elif source == SRC_UPLOAD:
        if upload is None:
            if page != "How it works":
                st.title("🌿 EcoChain Lens")
                st.info(
                    "Upload a CSV or Excel file in the sidebar, or switch to **Sample data** to see how the dashboard works. "
                    "Need a template? Open `validation_test_dataset.csv` from the project folder."
                )
                st.stop()
        else:
            df = load_upload(upload.name, upload.getvalue())
            source_note = f"Your file: {upload.name}"
    else:
        df, engine_note = load_warehouse()
        source_note = f"{engine_note} warehouse: synthetic 200,000-shipment dataset"
except UploadError as e:
    st.error(f"**Could not use this file.** {e}")
    st.stop()
except FileNotFoundError:
    st.error("Sample file `validation_test_dataset.csv` not found. Run `python make_validation_dataset.py`.")
    st.stop()
except Exception as e:
    if source == SRC_WAREHOUSE:
        st.error("Could not load the data. For the warehouse option run steps 01, 02 and 03 first (see README).")
    else:
        st.error(f"Could not load the data: {e}")
    st.stop()

if df.empty and page != "How it works":
    st.warning("No data to show yet.")
    st.stop()

if not df.empty:
    df = df.copy()
    df["UNREPORTED_CO2"] = (df["TOTAL_EXPECTED_CO2"] - df["TOTAL_REPORTED_CO2"]).clip(lower=0)
    df["UNDER_PCT"] = df["CO2_DISCREPANCY_PCT"].clip(lower=0)
    df["WHY"] = df.apply(audit_text.reason_line, axis=1)
    df["RISK"] = df["RISK_LEVEL"].map(RISK_LABEL)
    high = df[df["RISK_LEVEL"] == "HIGH"]


def suspects_table(frame: pd.DataFrame, height: int | None = None):
    show = frame[["SUPPLIER_NAME", "COUNTRY", "INDUSTRY", "RISK", "UNDER_PCT", "UNREPORTED_CO2", "WHY"]]
    st.dataframe(
        show,
        hide_index=True,
        width="stretch",
        height=height,
        column_config={
            "SUPPLIER_NAME": "Supplier",
            "COUNTRY": "Country",
            "INDUSTRY": "Sector",
            "RISK": "Risk",
            "UNDER_PCT": st.column_config.ProgressColumn(
                "Under-reporting",
                min_value=0,
                max_value=100,
                format="%.0f%%",
                help="How much less CO₂ the supplier reported than expected.",
            ),
            "UNREPORTED_CO2": st.column_config.NumberColumn("Missing CO₂ (t)", format="%.1f"),
            "WHY": "Why it is listed",
        },
    )


# ------------------------------------------------------------------ PAGE: Overview
if page == "Overview":
    st.title("🌿 EcoChain Lens")
    st.markdown(
        "**Which suppliers report less CO₂ than their shipments should produce?** "
        "We calculate what each supplier's shipments *should* emit (weight × distance × UK DEFRA factor) "
        "and compare it with what the supplier *reported*."
    )
    st.caption(f"Data: {source_note}")
    if not FACTORS_VERIFIED:
        st.caption("⚠️ Emission factors have not yet been checked against the official spreadsheet (see *How it works*).")

    gap_total = float(high["UNREPORTED_CO2"].sum())
    total_exp = float(df["TOTAL_EXPECTED_CO2"].sum())
    share = (gap_total / total_exp * 100) if total_exp else 0
    hotspot = high.groupby("INDUSTRY")["UNREPORTED_CO2"].sum().idxmax() if len(high) else "None"

    c1, c2, c3 = st.columns(3)
    c1.metric(
        "Suppliers to review first",
        f"{len(high):,} of {len(df):,}",
        help="HIGH risk: reported CO₂ is at least 20% below what shipments should produce (or 15%+ and statistically unusual).",
    )
    c2.metric(
        "CO₂ not accounted for",
        f"{gap_total:,.0f} t",
        delta=f"{share:.1f}% of all expected CO₂",
        delta_color="off",
        help="Expected minus reported CO₂, added up over HIGH-risk suppliers only.",
    )
    c3.metric(
        "Biggest hotspot (sector)",
        hotspot,
        help="The sector with the most missing CO₂ among HIGH-risk suppliers.",
    )

    st.subheader("Reported vs expected CO₂ per supplier")
    st.caption("Each dot is a supplier. Dots on the dashed line report what we expect. **Dots well below the line report too little.**")
    plot = df[(df["TOTAL_EXPECTED_CO2"] > 0) & (df["TOTAL_REPORTED_CO2"] > 0)]
    if not plot.empty:
        lo = float(min(plot["TOTAL_EXPECTED_CO2"].min(), plot["TOTAL_REPORTED_CO2"].min()))
        hi = float(max(plot["TOTAL_EXPECTED_CO2"].max(), plot["TOTAL_REPORTED_CO2"].max()))
        log = alt.Scale(type="log", domain=[lo * 0.8, hi * 1.25])
        dots = alt.Chart(plot).mark_circle(size=70, opacity=0.8).encode(
            x=alt.X("TOTAL_EXPECTED_CO2:Q", scale=log, title="Expected CO₂ (tonnes, log scale)"),
            y=alt.Y("TOTAL_REPORTED_CO2:Q", scale=log, title="Reported CO₂ (tonnes, log scale)"),
            color=alt.Color(
                "RISK_LEVEL:N",
                title="Risk",
                sort=["HIGH", "MEDIUM", "LOW"],
                scale=alt.Scale(domain=list(RISK_COLOR), range=list(RISK_COLOR.values())),
            ),
            tooltip=[
                alt.Tooltip("SUPPLIER_NAME:N", title="Supplier"),
                alt.Tooltip("COUNTRY:N", title="Country"),
                alt.Tooltip("TOTAL_EXPECTED_CO2:Q", title="Expected (t)", format=",.1f"),
                alt.Tooltip("TOTAL_REPORTED_CO2:Q", title="Reported (t)", format=",.1f"),
                alt.Tooltip("UNDER_PCT:Q", title="Under-reporting %", format=".0f"),
                alt.Tooltip("RISK_LEVEL:N", title="Risk"),
            ],
        )
        line = alt.Chart(pd.DataFrame({"x": [lo * 0.8, hi * 1.25], "y": [lo * 0.8, hi * 1.25]})).mark_line(
            strokeDash=[6, 4], color="#94A3B8"
        ).encode(x=alt.X("x:Q", scale=log), y=alt.Y("y:Q", scale=log))
        st.altair_chart((line + dots).properties(height=380), width="stretch")
    else:
        st.info("No positive expected and reported CO₂ values to plot.")

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Top 10 suppliers to review")
        if len(high):
            suspects_table(high.sort_values("RISK_SCORE", ascending=False).head(10), height=390)
            st.caption("Open the **Suppliers** page to filter, inspect one supplier and download a report.")
        else:
            st.success("No supplier is rated HIGH risk in this data.")
    with right:
        st.subheader("Where is the missing CO₂?")
        if len(high):
            tab1, tab2 = st.tabs(["By sector", "By country"])
            with tab1:
                st.bar_chart(high.groupby("INDUSTRY")["UNREPORTED_CO2"].sum().sort_values(ascending=False), color="#F87171")
            with tab2:
                st.bar_chart(high.groupby("COUNTRY")["UNREPORTED_CO2"].sum().sort_values(ascending=False), color="#F87171")
            st.caption("Tonnes of CO₂ missing from HIGH-risk suppliers' reports.")
        else:
            st.info("Nothing to chart.")

# ------------------------------------------------------------------ PAGE: Suppliers
elif page == "Suppliers":
    st.title("Suppliers")
    st.caption(f"Data: {source_note}")

    f1, f2, f3, f4 = st.columns([2, 2, 2, 3])
    levels = f1.multiselect("Risk", ["HIGH", "MEDIUM", "LOW"], default=["HIGH", "MEDIUM"], format_func=lambda x: RISK_LABEL[x])
    countries = f2.multiselect("Country", sorted(df["COUNTRY"].unique()))
    sectors = f3.multiselect("Sector", sorted(df["INDUSTRY"].unique()))
    query = f4.text_input("Search name or ID")

    view = df[df["RISK_LEVEL"].isin(levels)]
    if countries:
        view = view[view["COUNTRY"].isin(countries)]
    if sectors:
        view = view[view["INDUSTRY"].isin(sectors)]
    if query:
        q = query.lower()
        view = view[
            view["SUPPLIER_NAME"].str.lower().str.contains(q, regex=False)
            | view["SUPPLIER_ID"].str.lower().str.contains(q, regex=False)
        ]
    view = view.sort_values(["RISK_SCORE", "UNREPORTED_CO2"], ascending=False)

    st.markdown(f"**{len(view):,} supplier(s)** match.")
    if view.empty:
        st.info("No suppliers match these filters. Try adding more risk levels.")
        st.stop()

    suspects_table(view.head(500), height=320)
    st.download_button(
        "⬇️ Download this table (CSV)",
        view.drop(columns=["RISK"]).to_csv(index=False).encode(),
        "ecochain_suppliers.csv",
        "text/csv",
    )

    st.divider()
    st.subheader("Inspect one supplier")
    labels = {
        r.SUPPLIER_ID: f"{r.SUPPLIER_NAME} · {r.COUNTRY} · {r.INDUSTRY} — {r.UNDER_PCT:.0f}% under ({r.RISK_LEVEL.title()})"
        for r in view.head(500).itertuples()
    }
    chosen = st.selectbox("Supplier", list(labels), format_func=labels.get)
    row = df[df["SUPPLIER_ID"] == chosen].iloc[0]

    st.markdown(f"### {row['SUPPLIER_NAME']}  {RISK_LABEL[row['RISK_LEVEL']]}")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Reported CO₂", f"{row['TOTAL_REPORTED_CO2']:,.1f} t")
    m2.metric("Expected CO₂", f"{row['TOTAL_EXPECTED_CO2']:,.1f} t", help="Weight × distance × UK DEFRA factor, per mode.")
    m3.metric("Gap", f"{row['CO2_DISCREPANCY_PCT']:.1f}%", help="Positive = reported less than expected.")
    m4.metric("Risk score", f"{int(row['RISK_SCORE'])} / 100", help=f"LOW below {MEDIUM_SCORE}, HIGH from {HIGH_SCORE}.")

    ch1, ch2 = st.columns(2)
    with ch1:
        st.caption("Reported vs expected")
        cmp_df = pd.DataFrame({"Type": ["Reported", "Expected"], "CO₂ (t)": [row["TOTAL_REPORTED_CO2"], row["TOTAL_EXPECTED_CO2"]]})
        st.altair_chart(
            alt.Chart(cmp_df).mark_bar().encode(
                x=alt.X("Type:N", sort=["Reported", "Expected"], title=None),
                y=alt.Y("CO₂ (t):Q"),
                color=alt.Color("Type:N", legend=None, scale=alt.Scale(domain=["Reported", "Expected"], range=["#60A5FA", "#34D399"])),
            ).properties(height=240),
            width="stretch",
        )
    with ch2:
        st.caption("Where the expected CO₂ comes from (by transport mode)")
        mode_df = pd.DataFrame({
            "Mode": [audit_text.MODE_LABEL[m].title() for m in MODES],
            "CO₂ (t)": [float(row.get(f"EXP_CO2_{m}", 0) or 0) for m in MODES],
        })
        st.altair_chart(
            alt.Chart(mode_df).mark_bar(color="#A78BFA").encode(
                x=alt.X("Mode:N", sort=None, title=None),
                y="CO₂ (t):Q",
            ).properties(height=240),
            width="stretch",
        )

    st.markdown("#### Audit summary")
    key = f"ai_{chosen}"
    has_groq = bool(os.getenv("GROQ_API_KEY"))
    if has_groq and st.button("✨ Rewrite with AI (Groq)"):
        st.session_state[key] = audit_text.get_summary(row, use_llm=True)
    text, src = st.session_state.get(key) or audit_text.get_summary(row, use_llm=False)
    st.markdown(text)
    st.caption(
        "Written by the Groq AI model."
        if src == "groq"
        else "Built from the numbers above (template)." + ("" if has_groq else " Set GROQ_API_KEY to enable an AI-written version.")
    )
    st.download_button(
        "⬇️ Download supplier report (Markdown)",
        audit_text.report_markdown(row, text, src).encode(),
        f"{chosen}_review.md",
        "text/markdown",
    )
    st.caption("Informational only. Not legal, financial or regulatory advice; verify with a qualified professional.")

# ------------------------------------------------------------------ PAGE: How it works
else:
    st.title("How it works")
    st.markdown(
        "**In one sentence:** we work out how much CO₂ each supplier's shipments *should* cause, compare it with the CO₂ "
        "they *reported*, and rank the biggest gaps."
    )

    st.subheader("1 · The steps")
    st.markdown(
        "1. **Expected CO₂** for each shipment = weight (tonnes) × distance (km) × emission factor for its transport mode.\n"
        "2. **Add up** the shipments per supplier.\n"
        "3. **Gap %** = (expected − reported) ÷ expected × 100. Positive means the supplier reported *less* than expected.\n"
        f"4. **Risk score** = {SCORE_PER_PCT} × gap %, plus 15 if a machine-learning model (Isolation Forest) also finds the "
        "supplier's pattern unusual and the gap is already 5% or more. Capped at 100.\n"
        f"5. **Rating:** Low below {MEDIUM_SCORE} · Medium {MEDIUM_SCORE}–{HIGH_SCORE - 1} · High {HIGH_SCORE} and above."
    )
    st.table(pd.DataFrame({
        "Rating": ["🟢 Low", "🟠 Medium", "🔴 High"],
        "Roughly means": [
            f"Gap within normal reporting noise (under about {TOLERANCE_PCT:.0f}%)",
            f"Gap of about {TOLERANCE_PCT:.0f}% to {2 * TOLERANCE_PCT:.0f}%: worth a question",
            f"Gap of {2 * TOLERANCE_PCT:.0f}% or more: review first",
        ],
    }))

    st.subheader("2 · Emission factors used")
    st.caption(f"Source: {FACTOR_SOURCE}")
    st.table(pd.DataFrame([
        {
            "Mode": FACTOR_DESCRIPTIONS[m],
            "kg CO₂e per tonne-km": FACTORS_KG_PER_TKM[m],
            "tonnes CO₂e per tonne-km": f"{FACTORS[m]:.8f}",
        }
        for m in MODES
    ]))
    if FACTORS_VERIFIED:
        st.success(f"These values were checked against the official {FACTOR_YEAR} spreadsheet.")
    else:
        st.warning(
            f"These values have **not yet been checked** against the official {FACTOR_YEAR} spreadsheet. "
            "Open `factors.py`, compare the four numbers, then set `FACTORS_VERIFIED = True`."
        )

    st.subheader("3 · What this tool cannot tell you")
    st.markdown(
        "- **A gap is not proof of cheating.** It shows where to ask questions first.\n"
        "- The UK factors are designed for **UK operations**. Using them for suppliers in other countries is an approximation.\n"
        "- Each mode uses **one average factor**. Real trucks, ships and planes vary a lot by size, load and route.\n"
        "- Distances are taken as given. Whether well-to-tank emissions are included depends on the factor you choose.\n"
        "- The sample and warehouse datasets are **synthetic**. Accuracy on them says nothing certain about real suppliers."
    )

    st.subheader("4 · Plain-English glossary")
    st.markdown(
        "- **Scope 3:** emissions from a company's supply chain, not its own sites.\n"
        "- **Tonne-km:** moving one tonne of goods one kilometre.\n"
        "- **Isolation Forest:** a model that finds records that look different from most others.\n"
        "- **Under-reporting:** reporting less CO₂ than the shipments should cause."
    )

    st.subheader("5 · System status")
    st.table(pd.DataFrame([
        {"Component": "Local DuckDB (ecochain.db)", "Status": "✅ Found" if DB_PATH.exists() else "⚪ Not created"},
        {"Component": "Snowflake credentials", "Status": "✅ Set" if os.getenv("SNOWFLAKE_ACCOUNT") else "⚪ Not set"},
        {"Component": "Groq API key (AI summaries)", "Status": "✅ Set" if os.getenv("GROQ_API_KEY") else "⚪ Not set (template text used)"},
        {"Component": "Emission factors checked", "Status": "✅ Yes" if FACTORS_VERIFIED else "⚠️ Not yet"},
    ]))

    with st.expander("Live port air quality (context only, not used in scoring)"):
        st.caption("Current NO₂ near big ports from Open-Meteo. It is shown for interest; it does not change any risk rating.")
        if st.button("Load live port NO₂"):
            port_df = fetch_port_no2()
            if port_df is None:
                st.info("Could not reach the Open-Meteo service right now.")
            else:
                st.dataframe(port_df, hide_index=True, width="stretch")