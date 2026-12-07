"""
Single source of truth for emission factors.

Source: UK Government GHG Conversion Factors for Company Reporting 2026
        (DESNZ / DEFRA), sheet "Freighting goods".
"""

FACTORS_VERIFIED = False
FACTOR_YEAR = 2026
FACTOR_SOURCE = "UK Government GHG Conversion Factors 2026 (DESNZ / DEFRA) - Freighting goods"

# kg CO2e per tonne-km (copy from the official spreadsheet, then set FACTORS_VERIFIED = True)
FACTORS_KG_PER_TKM = {
    "AIR": 0.89939,    # Air freight, international / long-haul
    "TRUCK": 0.10356,  # Road freight, all HGVs, average laden
    "RAIL": 0.02583,   # Rail freight (changed in 2026 - verify first)
    "SEA": 0.01612,    # Sea freight, container ship, average
}

FACTOR_DESCRIPTIONS = {
    "AIR": "Air freight (international / long-haul)",
    "TRUCK": "Road freight (all HGVs, average laden)",
    "RAIL": "Rail freight",
    "SEA": "Sea freight (container ship, average)",
}

# tonnes CO2e per tonne-km (what the calculations use)
FACTORS = {mode: round(kg / 1000.0, 10) for mode, kg in FACTORS_KG_PER_TKM.items()}
MODES = tuple(FACTORS)


def expected_co2_tonnes(weight_tons: float, distance_km: float, mode: str) -> float:
    """Expected emissions of one shipment: tonnes x km x factor."""
    return weight_tons * distance_km * FACTORS[mode.upper().strip()]


def sql_mode_factor_case(column: str = "s.TRANSPORT_MODE") -> str:
    """SQL CASE expression returning the factor for a mode (NULL for unknown modes)."""
    whens = "\n".join(
        f"                WHEN UPPER(TRIM({column})) = '{m}' THEN {f:.10f}" for m, f in FACTORS.items()
    )
    return f"CASE\n{whens}\n ELSE NULL\n END"