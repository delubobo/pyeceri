"""OSHA 29 CFR 1926 Subpart M and Subpart R helper utilities for elevated tasks.

Provides standalone fall-protection trigger classification and guardrail height
compliance checks aligned with U.S. construction standards:
  - 29 CFR 1926.501(b)(1): Unprotected sides and edges >= 6 ft (1.8288 m)
  - 29 CFR 1926.501(b)(4): Holes / floor and roof openings >= 6 ft (1.8288 m)
  - 29 CFR 1926.501(b)(10): Low-slope roofs (<= 4:12 pitch) >= 6 ft (1.8288 m)
  - 29 CFR 1926.501(b)(11): Steep roofs (> 4:12 pitch, > 18.4349 deg) >= 6 ft
  - 29 CFR 1926.502(b)(1): Guardrail top-rail height 42 in +/- 3 in (0.9906 to 1.1430 m)
  - 29 CFR 1926.760(a)(1): Structural steel erection >= 15 ft (4.5720 m)
"""
from __future__ import annotations

import math
from typing import Any

# OSHA 29 CFR 1926 Subpart M / R metric thresholds
OSHA_GENERAL_FALL_M: float = 1.8288       # 6 ft
OSHA_STEEL_FALL_M: float = 4.5720         # 15 ft
OSHA_GUARDRAIL_NOMINAL_M: float = 1.0668  # 42 in
OSHA_GUARDRAIL_TOL_M: float = 0.0762      # +/- 3 in
OSHA_GUARDRAIL_MIN_M: float = OSHA_GUARDRAIL_NOMINAL_M - OSHA_GUARDRAIL_TOL_M  # 0.9906 m (39 in)
OSHA_GUARDRAIL_MAX_M: float = OSHA_GUARDRAIL_NOMINAL_M + OSHA_GUARDRAIL_TOL_M  # 1.1430 m (45 in)
OSHA_STEEP_SLOPE_DEG: float = math.degrees(math.atan(4.0 / 12.0))              # 18.4349488 deg (4:12)
EDGE_EXPOSURE_LIMIT_M: float = 3.0


def _validate_finite(name: str, value: float) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a numeric float, not bool.")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return val


def is_guardrail_compliant(top_rail_height_m: float) -> bool:
    """Return True if a guardrail top rail falls within OSHA 42 in +/- 3 in.

    Checks ``0.9906 m <= top_rail_height_m <= 1.1430 m`` (29 CFR 1926.502(b)(1)).
    """
    h = _validate_finite("top_rail_height_m", top_rail_height_m)
    return (OSHA_GUARDRAIL_MIN_M - 1e-12) <= h <= (OSHA_GUARDRAIL_MAX_M + 1e-12)


def classify_osha_trigger(
    h_m: float,
    theta_deg: float,
    d_unprot_m: float,
    work_category: str = "general",
    near_opening: bool = False,
    has_compliant_guardrail: bool = False,
) -> dict[str, Any]:
    """Classify applicable OSHA 29 CFR 1926 Subpart M / R fall-protection clauses.

    Parameters
    ----------
    h_m:
        Working height above lower level in meters.
    theta_deg:
        Working surface slope angle in degrees.
    d_unprot_m:
        Horizontal distance to nearest unprotected edge or opening in meters.
    work_category:
        Task surface category, such as ``"general"``, ``"roof_steep"``,
        ``"roof_low"``, ``"pitched_roof"``, ``"steel_erection"``,
        ``"steel_beam"``, ``"concrete_slab"``, or ``"scaffold"``.
    near_opening:
        True when the worker is within ``3.0 m`` of an unprotected floor/roof
        hole or skylight opening.
    has_compliant_guardrail:
        True when a compliant perimeter guardrail or rated hole cover is present.
    """
    h = _validate_finite("h_m", h_m)
    theta = _validate_finite("theta_deg", theta_deg)
    d = _validate_finite("d_unprot_m", d_unprot_m)

    if h < OSHA_GENERAL_FALL_M:
        return {
            "osha_triggered": False,
            "primary_clause": "None (<1.83 m)",
            "clauses": [],
            "recommended_controls": [],
        }

    triggers: list[str] = []
    controls: list[str] = []
    category = work_category.strip().lower()

    if near_opening and d <= EDGE_EXPOSURE_LIMIT_M and not has_compliant_guardrail:
        triggers.append("29 CFR 1926.501(b)(4)")
        controls.append("Install rated hole cover or skylight screen with perimeter guardrail")

    if category in ("roof_steep", "roof_low", "pitched_roof", "roofing"):
        if theta > OSHA_STEEP_SLOPE_DEG + 1e-3:
            triggers.append("29 CFR 1926.501(b)(11)")
            controls.append("Provide guardrail with toeboard, safety net, or PFAS with roof brackets")
        elif not has_compliant_guardrail and d <= EDGE_EXPOSURE_LIMIT_M:
            triggers.append("29 CFR 1926.501(b)(10)")
            controls.append("Install perimeter guardrail (1.07 m +/- 0.08 m) or warning-line plus PFAS")
    elif category in ("steel_beam", "steel_erection", "structural_steel"):
        if h >= OSHA_STEEL_FALL_M:
            triggers.append("29 CFR 1926.760(a)(1)")
            controls.append("Use PFAS, perimeter safety cable, or fall-arrest lifelines (>=15 ft steel)")
        if not has_compliant_guardrail and d <= EDGE_EXPOSURE_LIMIT_M:
            triggers.append("29 CFR 1926.501(b)(1)")
            controls.append("Install temporary perimeter guardrail or pre-erected stanchion cable system")
    else:
        if not has_compliant_guardrail and d <= EDGE_EXPOSURE_LIMIT_M:
            triggers.append("29 CFR 1926.501(b)(1)")
            controls.append(
                "Install OSHA 1926.502(b) perimeter guardrail (top rail 1.07 m +/- 0.08 m, midrail, toeboard)"
            )

    return {
        "osha_triggered": len(triggers) > 0,
        "primary_clause": triggers[0] if triggers else "Protected/Interior (>=1.83 m)",
        "clauses": triggers,
        "recommended_controls": controls,
    }
