"""Plain-English audit text for one supplier row: template (always works) + optional Groq LLM."""
from __future__ import annotations

import os

from factors import MODES

MODE_LABEL = {"AIR": "air freight", "TRUCK": "road freight", "RAIL": "rail freight", "SEA": "sea freight"}
LEVEL_WORDS = {"HIGH": "High", "MEDIUM": "Medium", "LOW": "Low"}
GROQ_MODEL = "llama-3.3-70b-versatile"


def main_mode(row) -> str:
    """Transport mode that contributes the most expected CO2 for this supplier."""
    shares = {m: float(row.get(f"EXP_CO2_{m}", 0) or 0) for m in MODES}
    return max(shares, key=shares.get) if any(shares.values()) else ""


def reason_line(row) -> str:
    """One short line for tables: why this supplier is listed."""
    gap = float(row["CO2_DISCREPANCY_PCT"])
    if gap > 0:
        text = f"Reports {gap:.0f}% less CO₂ than expected"
    elif gap < 0:
        text = f"Reports {abs(gap):.0f}% more CO₂ than expected"
    else:
        text = "Reported matches expected"
    mode = main_mode(row)
    if mode and gap > 0:
        text += f" (mostly {MODE_LABEL[mode]})"
    if int(row.get("ML_FLAG", 0)) == 1:
        text += "; unusual pattern"
    return text


def template_summary(row) -> str:
    gap = float(row["CO2_DISCREPANCY_PCT"])
    exp, rep = float(row["TOTAL_EXPECTED_CO2"]), float(row["TOTAL_REPORTED_CO2"])
    missing = max(exp - rep, 0.0)
    mode = main_mode(row)
    lines = [
        f"**What we found.** {row['SUPPLIER_NAME']} reported **{rep:,.1f} t CO₂**, while its "
        f"{int(row['TOTAL_SHIPMENTS'])} shipment(s) should produce about **{exp:,.1f} t** using UK DESNZ/DEFRA "
        f"freight factors. That is a gap of **{gap:.1f}%** ({missing:,.1f} t not accounted for)"
        + (f", mostly from {MODE_LABEL[mode]}." if mode else "."),
        f"**Risk rating.** {LEVEL_WORDS.get(row['RISK_LEVEL'], row['RISK_LEVEL'])} (score {int(row['RISK_SCORE'])}/100)."
        + (" The statistical model also found this supplier's reporting pattern unusual." if int(row.get("ML_FLAG", 0)) == 1 else ""),
        "**What this does not prove.** A gap is a reason to ask questions, not proof of wrongdoing. Honest causes include "
        "different routes or vehicles than the average assumed, different emission factors or scope, "
        "missing shipments, or data entry errors.",
        "**Suggested next steps.** Ask the supplier for its calculation method and emission factors; request fuel records "
        "or carrier invoices for a sample of shipments; compare actual routes with the distances used here; "
        "re-check after the supplier replies.",
    ]
    return "\n\n".join(lines)


def groq_summary(row, api_key: str, timeout: int = 12) -> str | None:
    """Ask Groq to rewrite the facts as a short audit note. Returns None on any failure."""
    import requests

    facts = (
        f"Supplier: {row['SUPPLIER_NAME']} ({row['SUPPLIER_ID']}); sector {row['INDUSTRY']}; country {row['COUNTRY']}. "
        f"Shipments: {int(row['TOTAL_SHIPMENTS'])}. Reported CO2: {float(row['TOTAL_REPORTED_CO2']):,.2f} t. "
        f"Expected CO2 (UK DESNZ/DEFRA freight factors): {float(row['TOTAL_EXPECTED_CO2']):,.2f} t. "
        f"Gap: {float(row['CO2_DISCREPANCY_PCT']):.1f}% under-reporting. Risk: {row['RISK_LEVEL']} ({int(row['RISK_SCORE'])}/100)."
    )
    prompt = (
        "You are an ESG compliance analyst. Using ONLY the facts below, write a short audit note (max 120 words) "
        "with three headings: Finding, Possible innocent explanations, Recommended next steps. "
        "Do not invent numbers, laws or regulations. Do not accuse the supplier of fraud.\n\n" + facts
    )
    try:
        res = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={"model": GROQ_MODEL, "temperature": 0.2, "messages": [{"role": "user", "content": prompt}]},
            timeout=timeout,
        )
        if res.status_code == 200:
            return res.json()["choices"][0]["message"]["content"]
    except Exception:  # noqa: BLE001
        pass
    return None


def get_summary(row, use_llm: bool = False) -> tuple[str, str]:
    """Returns (text, source) where source is 'groq' or 'template'."""
    key = os.getenv("GROQ_API_KEY", "")
    if use_llm and key:
        text = groq_summary(row, key)
        if text:
            return text, "groq"
    return template_summary(row), "template"


def report_markdown(row, summary: str, source: str) -> str:
    return (
        f"# Supplier review: {row['SUPPLIER_NAME']} ({row['SUPPLIER_ID']})\n\n"
        f"- Country: {row['COUNTRY']}\n- Sector: {row['INDUSTRY']}\n- Shipments: {int(row['TOTAL_SHIPMENTS'])}\n"
        f"- Reported CO2: {float(row['TOTAL_REPORTED_CO2']):,.2f} t\n- Expected CO2: {float(row['TOTAL_EXPECTED_CO2']):,.2f} t\n"
        f"- Gap: {float(row['CO2_DISCREPANCY_PCT']):.1f}%\n- Risk: {row['RISK_LEVEL']} ({int(row['RISK_SCORE'])}/100)\n\n"
        f"{summary}\n\n---\n*Summary source: {source}. Informational only; not legal, financial or regulatory advice. "
        f"Verify with a qualified professional.*\n"
    )
