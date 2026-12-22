"""OSHA 29 CFR 1926 Subpart L, M, and R fall-hazard review utilities.

Provides standalone fall-protection review prompts and guardrail height
compliance checks aligned with U.S. construction standards:
  - 29 CFR 1926.451(g) (Subpart L): Scaffolds > 10 ft (3.0480 m); erection/dismantling per (g)(2)
  - 29 CFR 1926.501(b)(1) (Subpart M): Unprotected sides and edges >= 6 ft (1.8288 m)
  - 29 CFR 1926.501(b)(4) (Subpart M): Holes > 6 ft fall-through (i); rated covers at any height (ii)/(iii)
  - 29 CFR 1926.501(b)(10) (Subpart M): Low-slope roofs (<= 4:12 pitch) >= 6 ft (1.8288 m)
  - 29 CFR 1926.501(b)(11) (Subpart M): Steep roofs (> 4:12 pitch, > 18.4349 deg) >= 6 ft
  - 29 CFR 1926.502(b)(1) (Subpart M): Guardrail top rail 42 +/- 3 in (0.9906 to 1.1430 m; >45 in conditional)
  - 29 CFR 1926.760(a)(1) (Subpart R): Structural steel erection > 15 ft (4.5720 m); connectors/CDZs per (b)/(c)

Note: These helpers provide pre-task hazard review prompts and do not replace a
competent person's site-specific OSHA compliance determination.
"""
from __future__ import annotations

import math
from typing import Any

# OSHA 29 CFR 1926 Subpart L / M / R metric equivalents of controlling U.S. customary thresholds
OSHA_GENERAL_FALL_M: float = 1.8288       # 6 ft (Subpart M general >= 6 ft)
OSHA_SCAFFOLD_FALL_M: float = 3.0480      # 10 ft (Subpart L scaffolds > 10 ft)
OSHA_STEEL_FALL_M: float = 4.5720         # 15 ft (Subpart R steel erection > 15 ft)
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
    """Return True if a guardrail top rail falls within standard OSHA 42 +/- 3 in.

    Checks ``0.9906 m <= top_rail_height_m <= 1.1430 m`` (29 CFR 1926.502(b)(1);
    heights above 45 in are conditionally permitted only when all other 1926.502(b)
    criteria are satisfied).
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
    """Return OSHA 29 CFR 1926 Subpart L / M / R fall-hazard review prompts.

    Never infers a compliant physical barrier merely because ``d_unprot_m > 3.0 m``.
    """
    h = _validate_finite("h_m", h_m)
    theta = _validate_finite("theta_deg", theta_deg)
    d = _validate_finite("d_unprot_m", d_unprot_m)

    triggers: list[str] = []
    controls: list[str] = []
    category = work_category.strip().lower()

    # Holes / skylights: 1926.501(b)(4)(ii)/(iii) covers apply regardless of 6 ft; (i) fall-through > 6 ft
    if near_opening and not has_compliant_guardrail:
        triggers.append("29 CFR 1926.501(b)(4)")
        if h > OSHA_GENERAL_FALL_M:
            controls.append(
                "Review 1926.501(b)(4)(i)-(iii): PFAS, rated hole cover, or guardrail (> 6 ft fall-through)"
            )
        else:
            controls.append(
                "Review 1926.501(b)(4)(ii)-(iii): rated hole cover for tripping/stepping and object protection"
            )

    # Scaffolds: excluded from Subpart M (1926.500(a)(2)(i)); governed by Subpart L (> 10 ft)
    if category in ("scaffold", "scaffolding", "supported_scaffold"):
        if h > OSHA_SCAFFOLD_FALL_M:
            if not has_compliant_guardrail:
                triggers.append("29 CFR 1926.451(g)")
                controls.append(
                    "Review Subpart L 1926.451(g) (> 10 ft): guardrails/PFAS; check (g)(2) for erection/dismantling"
                )
            else:
                primary = triggers[0] if triggers else "Subpart L Guarded Scaffold (> 10 ft; verify 1926.451(g))"
                return {
                    "osha_triggered": len(triggers) > 0,
                    "primary_clause": primary,
                    "clauses": triggers,
                    "recommended_controls": controls,
                }
        else:
            primary = triggers[0] if triggers else "Subpart L Scaffold (<= 10 ft; verify competent-person/site rules)"
            return {
                "osha_triggered": len(triggers) > 0,
                "primary_clause": primary,
                "clauses": triggers,
                "recommended_controls": controls,
            }

    # Structural steel erection: Subpart R (1926.760(a)(1), > 15 ft; connectors/CDZ per (b)/(c))
    elif category in ("steel_beam", "steel_erection", "structural_steel"):
        if h > OSHA_STEEL_FALL_M:
            if not has_compliant_guardrail:
                triggers.append("29 CFR 1926.760(a)(1)")
                controls.append(
                    "Review Subpart R 1926.760(a)(1) (> 15 ft): guardrails, safety net, or PFAS; check (b)/(c) for connectors/CDZ"
                )
            else:
                primary = triggers[0] if triggers else "Subpart R Guarded Steel (> 15 ft; verify perimeter cable/rail)"
                return {
                    "osha_triggered": len(triggers) > 0,
                    "primary_clause": primary,
                    "clauses": triggers,
                    "recommended_controls": controls,
                }
        else:
            primary = (
                triggers[0]
                if triggers
                else "Subpart R Steel (<= 15 ft; verify 1926.760 scope & site 6 ft policy)"
            )
            return {
                "osha_triggered": len(triggers) > 0,
                "primary_clause": primary,
                "clauses": triggers,
                "recommended_controls": controls,
            }

    # Roofing & general Subpart M work (>= 6 ft = 1.8288 m)
    elif h >= OSHA_GENERAL_FALL_M:
        if category in ("roof_steep", "roof_low", "pitched_roof", "roofing"):
            if theta > OSHA_STEEP_SLOPE_DEG + 1e-6:
                if not has_compliant_guardrail:
                    triggers.append("29 CFR 1926.501(b)(11)")
                    controls.append(
                        "Review Steep Roof 1926.501(b)(11) (> 4:12): guardrails with toeboards, safety nets, or PFAS"
                    )
            else:
                if not has_compliant_guardrail:
                    triggers.append("29 CFR 1926.501(b)(10)")
                    controls.append(
                        "Review Low-Slope Roof 1926.501(b)(10) (<= 4:12): guardrails, safety net, PFAS, or warning-line + guardrail/net/PFAS/safety-monitoring system"
                    )
        else:
            if not has_compliant_guardrail:
                triggers.append("29 CFR 1926.501(b)(1)")
                if d <= EDGE_EXPOSURE_LIMIT_M:
                    controls.append(
                        "Review 1926.501(b)(1) (>= 6 ft): guardrails (42 +/- 3 in), safety nets, or PFAS; check (b)(2)/(b)(5)"
                    )
                else:
                    controls.append(
                        "Unprotected deck >= 6 ft (> 3 m from edge): verify perimeter barrier/warning controls per 1926.501(b)(1)"
                    )
    else:
        primary = (
            triggers[0]
            if triggers
            else "Below 6 ft general trigger (verify holes, dangerous equipment, & site rules)"
        )
        return {
            "osha_triggered": len(triggers) > 0,
            "primary_clause": primary,
            "clauses": triggers,
            "recommended_controls": controls,
        }

    if triggers:
        primary = triggers[0]
    elif has_compliant_guardrail:
        primary = "Guarded / Protected (>= 6 ft; verify 1926.502(b) rail criteria)"
    else:
        primary = "Review applicable OSHA fall-protection rules"

    return {
        "osha_triggered": len(triggers) > 0,
        "primary_clause": primary,
        "clauses": triggers,
        "recommended_controls": controls,
    }
