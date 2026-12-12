"""Published ECERI field reference tables (Lan & Awolusi, 2026).

Contains:
  - Table 2 (p. 514): Surface Condition Ordinal Scale (s in {0, 1, 2, 3}).
  - Table 9 (p. 530): Five-band ECERI Control Mapping Matrix across Height,
    Slope, Surface, and Edge risk drivers.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SurfaceLevel:
    """Published Table 2 ordinal surface condition entry."""

    score: int
    label: str
    description: str


@dataclass(frozen=True)
class ControlBand:
    """Published Table 9 ergonomic risk control mapping band."""

    band: str
    score_range: str
    priority: str
    emphasis: str
    controls: dict[str, str]


# Verbatim Table 2 Surface Condition Scale (Journal of Safety Research, 97, p. 514)
SURFACE_CONDITION_SCALE: dict[int, SurfaceLevel] = {
    0: SurfaceLevel(
        score=0,
        label="Optimal",
        description="Dry, clean, uniform (dry plywood, steel grating)",
    ),
    1: SurfaceLevel(
        score=1,
        label="Fair",
        description="Minor debris/moisture (sawdust, dew, dust)",
    ),
    2: SurfaceLevel(
        score=2,
        label="Challenging",
        description="Uneven/oily/wet (wet metal, ice patches, gravel, oil)",
    ),
    3: SurfaceLevel(
        score=3,
        label="Hazardous",
        description="Slippery/loose/irregular (continuous ice, thick oil, gaps > 25 mm, unconsolidated material)",
    ),
}

# Verbatim Table 9 Control Mapping Matrix (Journal of Safety Research, 97, p. 530)
CONTROL_MAPPING_MATRIX: dict[str, ControlBand] = {
    "Negligible": ControlBand(
        band="Negligible",
        score_range="1",
        priority="Routine Monitoring",
        emphasis="Maintain Current Controls",
        controls={
            "Height": "Verify tie-off policy coverage",
            "Slope": "Confirm designated access paths",
            "Surface": "Enforce housekeeping",
            "Edge": "Confirm guardrail integrity",
        },
    ),
    "Low": ControlBand(
        band="Low",
        score_range="2 to 3",
        priority="Procedural Review",
        emphasis="Administrative & Process Controls",
        controls={
            "Height": "Schedule shorter exposure durations",
            "Slope": "Mandate high-traction footwear",
            "Surface": "Pre-treat surfaces for moisture",
            "Edge": "Mark clear travel lanes and no-go zones",
        },
    ),
    "Medium": ControlBand(
        band="Medium",
        score_range="4 to 7",
        priority="Intervention Planning Required",
        emphasis="Enhanced Administrative & Simple Engineering",
        controls={
            "Height": "Implement formal work/rest cycles",
            "Slope": "Use mechanical assistance for load carrying (e.g., material hoist)",
            "Surface": "Deploy anti-slip mats or grating",
            "Edge": "Relocate materials staging further from edges",
        },
    ),
    "High": ControlBand(
        band="High",
        score_range="8 to 10",
        priority="Immediate Intervention Required",
        emphasis="Primary Engineering Controls",
        controls={
            "Height": "Install temporary work platforms or scissor lifts",
            "Slope": "Add temporary stairways or staging planks",
            "Surface": "Install temporary flooring system over irregular surfaces",
            "Edge": "Add toe boards and debris netting to guardrails",
        },
    ),
    "Very High": ControlBand(
        band="Very High",
        score_range="11+",
        priority="Stop Work; Re-engineer Task",
        emphasis="Elimination & Substitution",
        controls={
            "Height": "Shift work to an aerial lift or perform pre-fabrication at ground level",
            "Slope": "Use remotely operated tools to avoid on-slope tasks",
            "Surface": "Postpone work until surface conditions are optimal",
            "Edge": "Redesign the task to be performed away from the edge entirely",
        },
    ),
}


def describe_surface_condition(s: int | float) -> SurfaceLevel:
    """Return the Table 2 surface condition record for an ordinal surface score.

    Non-integer values in [0, 3] are rounded to the nearest integer rubric anchor.
    """
    if isinstance(s, bool):
        raise ValueError("Surface condition s must be a numeric value in [0, 3], not bool.")
    val = float(s)
    if val != val or val in (float("inf"), float("-inf")):
        raise ValueError("Surface condition s must be finite.")
    idx = int(min(max(round(val), 0), 3))
    return SURFACE_CONDITION_SCALE[idx]


def get_control_recommendation(
    action_band: str,
    dominant_factor: str | None = None,
) -> dict[str, str]:
    """Look up Table 9 priority, control emphasis, and factor-targeted action.

    Parameters
    ----------
    action_band:
        One of ``"Negligible"``, ``"Low"``, ``"Medium"``, ``"High"``, ``"Very High"``.
    dominant_factor:
        One of ``"Height"``, ``"Slope"``, ``"Surface"``, ``"Edge"``, ``"None"``,
        or ``None``. When ``"None"`` or ``None``, returns a summary noting no
        contextual elevation amplification is active.
    """
    if action_band not in CONTROL_MAPPING_MATRIX:
        valid = ", ".join(CONTROL_MAPPING_MATRIX.keys())
        raise ValueError(f"Unknown action_band '{action_band}'. Expected one of: {valid}.")
    row = CONTROL_MAPPING_MATRIX[action_band]
    if dominant_factor is None or dominant_factor == "None":
        return {
            "band": row.band,
            "score_range": row.score_range,
            "priority": row.priority,
            "emphasis": row.emphasis,
            "dominant_factor": "None",
            "recommended_control": f"{row.emphasis}: address flat-ground postural REBA drivers",
        }
    if dominant_factor not in row.controls:
        valid_f = ", ".join(row.controls.keys())
        raise ValueError(
            f"Unknown dominant_factor '{dominant_factor}'. Expected one of: {valid_f}, or 'None'."
        )
    return {
        "band": row.band,
        "score_range": row.score_range,
        "priority": row.priority,
        "emphasis": row.emphasis,
        "dominant_factor": dominant_factor,
        "recommended_control": row.controls[dominant_factor],
    }
