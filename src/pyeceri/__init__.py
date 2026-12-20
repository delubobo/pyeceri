"""pyeceri: Open-source reference implementation of ECERI (Lan & Awolusi, 2026).

Implements the Elevated Construction Ergonomic Risk Index (ECERI) published in:
  Lan, R., & Awolusi, I. (2026). ECERI: A context-aware extension of REBA for
  elevated construction ergonomic risk. Journal of Safety Research, 97, 509-532.
  https://doi.org/10.1016/j.jsr.2026.04.014
"""
from __future__ import annotations

from pyeceri.core import (
    ACTION_LEVEL_NAMES,
    ALPHA_H,
    BETA_THETA,
    D_MAX_M,
    GAMMA_D,
    H_MAX_M,
    NORM_DIVISOR,
    PHI_MAX,
    R0_MAX,
    R0_MIN,
    S_MAX,
    THETA_MAX_DEG,
    W_D,
    W_H,
    W_HS,
    W_HTH,
    W_S,
    W_SD,
    W_THETA,
    ECERIResult,
    action_level_index,
    action_level_index_vec,
    action_level_name,
    compute_eceri,
    compute_eceri_batch,
    f1_height,
    f2_surface,
    f3_slope,
    f4_edge,
)
from pyeceri.dataframe import score_csv, score_dataframe
from pyeceri.osha import (
    OSHA_GENERAL_FALL_M,
    OSHA_GUARDRAIL_MAX_M,
    OSHA_GUARDRAIL_MIN_M,
    OSHA_GUARDRAIL_NOMINAL_M,
    OSHA_GUARDRAIL_TOL_M,
    OSHA_SCAFFOLD_FALL_M,
    OSHA_STEEL_FALL_M,
    OSHA_STEEP_SLOPE_DEG,
    classify_osha_trigger,
    is_guardrail_compliant,
)
from pyeceri.simulate import simulate_tier2_scenarios, summarize_simulation
from pyeceri.tables import (
    CONTROL_MAPPING_MATRIX,
    SURFACE_CONDITION_SCALE,
    ControlBand,
    SurfaceLevel,
    describe_surface_condition,
    get_control_recommendation,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    # Core constants
    "H_MAX_M",
    "S_MAX",
    "THETA_MAX_DEG",
    "D_MAX_M",
    "ALPHA_H",
    "BETA_THETA",
    "GAMMA_D",
    "W_H",
    "W_S",
    "W_THETA",
    "W_D",
    "W_HS",
    "W_HTH",
    "W_SD",
    "NORM_DIVISOR",
    "PHI_MAX",
    "R0_MIN",
    "R0_MAX",
    "ACTION_LEVEL_NAMES",
    # Core API
    "ECERIResult",
    "f1_height",
    "f2_surface",
    "f3_slope",
    "f4_edge",
    "action_level_index",
    "action_level_name",
    "action_level_index_vec",
    "compute_eceri",
    "compute_eceri_batch",
    # Tabular / CSV API
    "score_dataframe",
    "score_csv",
    # OSHA helpers
    "OSHA_GENERAL_FALL_M",
    "OSHA_SCAFFOLD_FALL_M",
    "OSHA_STEEL_FALL_M",
    "OSHA_GUARDRAIL_NOMINAL_M",
    "OSHA_GUARDRAIL_TOL_M",
    "OSHA_GUARDRAIL_MIN_M",
    "OSHA_GUARDRAIL_MAX_M",
    "OSHA_STEEP_SLOPE_DEG",
    "is_guardrail_compliant",
    "classify_osha_trigger",
    # Published reference tables
    "SurfaceLevel",
    "ControlBand",
    "SURFACE_CONDITION_SCALE",
    "CONTROL_MAPPING_MATRIX",
    "describe_surface_condition",
    "get_control_recommendation",
    # Tier 2 Monte Carlo simulator
    "simulate_tier2_scenarios",
    "summarize_simulation",
]
