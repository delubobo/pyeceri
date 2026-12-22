"""Core mathematical engine for the Elevated Construction Ergonomic Risk Index (ECERI).

Implements the exact formulation published in:
  Lan, R., & Awolusi, I. (2026). ECERI: A context-aware extension of REBA for
  elevated construction ergonomic risk. Journal of Safety Research, 97, 509-532.
  https://doi.org/10.1016/j.jsr.2026.04.014

Core equations:
  R_ECERI = R_0 * (1 + Phi(x)),   Phi(x) in [0, 0.40]
  Phi(x)  = (1 / 3.0) * [
      w1 * f1(h) + w2 * f2(s) + w3 * f3(theta) + w4 * f4(d)
      + w12 * f1(h) * f2(s) + w13 * f1(h) * f3(theta) + w24 * f2(s) * f4(d)
  ]

where:
  R_0       in [1, 15] is the flat-ground postural REBA score (dimensionless).
  f1(h)     = (min(max(h, 0), 30.0) / 30.0) ** 0.8    (w1 = 0.30, height h in m).
  f2(s)     = min(max(s, 0), 3.0) / 3.0               (w2 = 0.20, surface s in [0, 3]).
  f3(theta) = (min(max(theta, 0), 45.0) / 45.0) ** 1.2 (w3 = 0.30, slope theta in deg).
  f4(d)     = 1.0 - (min(max(d, 0), 3.0) / 3.0) ** 0.7 (w4 = 0.20, edge distance d in m).
  w12 = 0.05 (Height x Surface), w13 = 0.10 (Height x Slope), w24 = 0.05 (Surface x Edge).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np

from pyeceri.tables import get_control_recommendation

# Published JSR 2026 ECERI domain upper bounds
H_MAX_M: float = 30.0
S_MAX: float = 3.0
THETA_MAX_DEG: float = 45.0
D_MAX_M: float = 3.0

# Published JSR 2026 nonlinear scaling exponents
ALPHA_H: float = 0.8
BETA_THETA: float = 1.2
GAMMA_D: float = 0.7

# Published JSR 2026 main-effect and interaction weights
W_H: float = 0.30
W_S: float = 0.20
W_THETA: float = 0.30
W_D: float = 0.20
W_HS: float = 0.05   # w12: Height x Surface
W_HTH: float = 0.10  # w13: Height x Slope
W_SD: float = 0.05   # w24: Surface x Edge
NORM_DIVISOR: float = 3.0  # Sum(w) = 1.20 -> exact upper bound Phi_max = 0.40
PHI_MAX: float = (W_H + W_S + W_THETA + W_D + W_HS + W_HTH + W_SD) / NORM_DIVISOR

# Valid baseline postural REBA score bounds (Hignett & McAtamney, 2000)
R0_MIN: float = 1.0
R0_MAX: float = 15.0

ClassifyMode = Literal["rounded_int", "rounded_1dp", "raw"]
VALID_CLASSIFY_MODES: tuple[str, str, str] = ("rounded_int", "rounded_1dp", "raw")

# Standard five-band REBA / ECERI action levels
# 0 (Negligible): < 2.0        (REBA 1)
# 1 (Low):        [2.0, 4.0)   (REBA 2 to 3)
# 2 (Medium):     [4.0, 8.0)   (REBA 4 to 7)
# 3 (High):       [8.0, 11.0)  (REBA 8 to 10)
# 4 (Very High):  >= 11.0      (REBA 11+)
ACTION_LEVEL_NAMES: tuple[str, ...] = (
    "Negligible",
    "Low",
    "Medium",
    "High",
    "Very High",
)

FACTOR_LABELS: tuple[str, ...] = ("Height", "Slope", "Edge", "Surface")


def _validate_classify_mode(classify_on: str) -> str:
    if classify_on not in VALID_CLASSIFY_MODES:
        raise ValueError(
            f"classify_on must be 'rounded_int', 'rounded_1dp', or 'raw', got {classify_on!r}."
        )
    return classify_on


def _round_half_away_scalar(val: float) -> float:
    return math.copysign(math.floor(abs(val) + 0.5), val)


def _round_half_away_vec(arr: np.ndarray) -> np.ndarray:
    return np.copysign(np.floor(np.abs(arr) + 0.5), arr)


def _validate_scalar_finite(name: str, value: float) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a real number, not bool.")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return val


def _validate_array_finite(name: str, values: Any) -> np.ndarray:
    arr = np.asarray(values)
    if arr.dtype == np.bool_:
        raise ValueError(f"{name} must be numeric, not boolean.")
    arr_f = np.asarray(arr, dtype=float)
    if not np.all(np.isfinite(arr_f)):
        raise ValueError(f"{name} contains non-finite values (NaN or Inf).")
    return arr_f


def _validate_height_gate(height_gate_m: float) -> float:
    gate = _validate_scalar_finite("height_gate_m", height_gate_m)
    if gate < 0.0:
        raise ValueError(f"height_gate_m must be >= 0.0, got {gate}.")
    return gate


def action_level_index(score: float, *, classify_on: ClassifyMode = "rounded_int") -> int:
    """Return integer action level 0..4 aligned to REBA / ECERI thresholds.

    Parameters
    ----------
    score:
        Ergonomic risk score (REBA or ECERI).
    classify_on:
        ``"rounded_int"`` (default, nearest-integer half-away-from-zero matching
        Lan & Awolusi 2026 Table 5, Tier 2 Monte Carlo, Fig. 14, Excel, and the
        web calculator), ``"rounded_1dp"`` (1-decimal rounding), or ``"raw"``
        (unrounded float threshold comparison).
    """
    _validate_classify_mode(classify_on)
    val = _validate_scalar_finite("score", score)
    if classify_on == "rounded_int":
        val = _round_half_away_scalar(val)
    elif classify_on == "rounded_1dp":
        val = round(val, 1)
    if val < 2.0:
        return 0
    if val < 4.0:
        return 1
    if val < 8.0:
        return 2
    if val < 11.0:
        return 3
    return 4


def action_level_name(score: float, *, classify_on: ClassifyMode = "rounded_int") -> str:
    """Return canonical action-level band name for an ergonomic risk score."""
    return ACTION_LEVEL_NAMES[action_level_index(score, classify_on=classify_on)]


def action_level_index_vec(
    scores: Any,
    *,
    classify_on: ClassifyMode = "rounded_int",
) -> np.ndarray:
    """Vectorized action-level index (0..4) for NumPy score arrays."""
    _validate_classify_mode(classify_on)
    s = _validate_array_finite("scores", scores)
    if classify_on == "rounded_int":
        s = _round_half_away_vec(s)
    elif classify_on == "rounded_1dp":
        s = np.round(s, 1)
    out = np.zeros(s.shape, dtype=np.int32)
    out = np.where(s >= 2.0, 1, out)
    out = np.where(s >= 4.0, 2, out)
    out = np.where(s >= 8.0, 3, out)
    out = np.where(s >= 11.0, 4, out)
    return out


def f1_height(h_m: float | np.ndarray, *, height_gate_m: float = 0.0) -> np.ndarray:
    """Normalized height factor f1(h) = (min(max(h, 0), 30) / 30) ** 0.8.

    When ``height_gate_m > 0`` (for example ``1.8288`` m for OSHA 6 ft fall
    protection activation), heights strictly below ``height_gate_m`` yield 0.0.
    """
    gate = _validate_height_gate(height_gate_m)
    h = _validate_array_finite("h_m", h_m)
    h_eff = np.where(h >= gate, np.clip(h, 0.0, H_MAX_M), 0.0)
    return np.power(h_eff / H_MAX_M, ALPHA_H)


def f2_surface(s: float | np.ndarray) -> np.ndarray:
    """Normalized surface condition factor f2(s) = min(max(s, 0), 3) / 3."""
    sv = np.clip(_validate_array_finite("s", s), 0.0, S_MAX)
    return sv / S_MAX


def f3_slope(theta_deg: float | np.ndarray) -> np.ndarray:
    """Normalized slope angle factor f3(theta) = (min(max(theta, 0), 45) / 45) ** 1.2."""
    th = np.clip(_validate_array_finite("theta_deg", theta_deg), 0.0, THETA_MAX_DEG)
    return np.power(th / THETA_MAX_DEG, BETA_THETA)


def f4_edge(
    d_m: float | np.ndarray,
    *,
    unprotected_mask: bool | np.ndarray | None = None,
) -> np.ndarray:
    """Normalized edge proximity factor f4(d) = 1 - (min(max(d, 0), 3) / 3) ** 0.7.

    When ``unprotected_mask`` is supplied, elements marked False (protected by
    compliant guardrails or covers) evaluate to 0.0.
    """
    d = np.clip(_validate_array_finite("d_m", d_m), 0.0, D_MAX_M)
    f4 = 1.0 - np.power(d / D_MAX_M, GAMMA_D)
    if unprotected_mask is not None:
        mask = np.asarray(unprotected_mask, dtype=bool)
        f4 = np.where(mask, f4, 0.0)
    return f4


@dataclass(frozen=True)
class ECERIResult:
    """Complete scalar ECERI evaluation record for a single elevated work state."""

    r0: float
    h_m: float
    s: float
    theta_deg: float
    d_m: float
    unprotected_edge: bool
    height_gate_m: float
    classify_on: str
    f1: float
    f2: float
    f3: float
    f4: float
    c_height: float
    c_surface: float
    c_slope: float
    c_edge: float
    c_inter_hs: float
    c_inter_hth: float
    c_inter_sd: float
    c_interactions: float
    phi: float
    phi_pct: float
    r_eceri: float
    r_eceri_rounded_1dp: float
    reba_level: int
    eceri_level: int
    reba_band: str
    eceri_band: str
    reclassified_up: bool
    dominant_factor: str
    tied_dominant_factors: tuple[str, ...]
    dominant_factor_display: str
    control_priority: str
    control_emphasis: str
    recommended_control: str

    @property
    def factor_contributions_pct(self) -> dict[str, float]:
        """Return additive percentage-point contributions summing to ``phi_pct``."""
        return {
            "Height": self.c_height * 100.0,
            "Slope": self.c_slope * 100.0,
            "Edge": self.c_edge * 100.0,
            "Surface": self.c_surface * 100.0,
            "HeightXSurface": self.c_inter_hs * 100.0,
            "HeightXSlope": self.c_inter_hth * 100.0,
            "SurfaceXEdge": self.c_inter_sd * 100.0,
            "InteractionsTotal": self.c_interactions * 100.0,
            "TotalPhi": self.phi_pct,
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize the evaluation record to a plain Python dictionary."""
        return asdict(self)


def compute_eceri(
    r0: float,
    h_m: float,
    s: float,
    theta_deg: float,
    d_m: float,
    *,
    unprotected_edge: bool = True,
    height_gate_m: float = 0.0,
    classify_on: ClassifyMode = "rounded_int",
) -> ECERIResult:
    """Compute exact ECERI risk score, factor decomposition, and control mapping.

    Parameters
    ----------
    r0:
        Flat-ground postural REBA score in ``[1, 15]``.
    h_m:
        Working height above lower level in meters (clipped to ``[0, 30]``).
    s:
        Ordinal surface condition in ``[0, 3]`` (0 Optimal to 3 Hazardous).
    theta_deg:
        Surface slope angle in degrees (clipped to ``[0, 45]``).
    d_m:
        Distance to nearest unprotected fall edge or opening in meters
        (clipped to ``[0, 3]``).
    unprotected_edge:
        Set False when compliant guardrails or covers eliminate edge fall risk
        (forces ``f4 = 0`` and removes ``Surface x Edge`` interaction).
    height_gate_m:
        Optional height activation gate in meters. Defaults to ``0.0`` for
        direct parity with Lan & Awolusi (2026) Eqs. (1)-(6); pass ``1.8288``
        to enforce the OSHA 6 ft elevated-work threshold on ``f1(h)``.
    classify_on:
        ``"rounded_int"`` (default, nearest-integer half-away-from-zero matching
        Lan & Awolusi 2026 Table 5, Tier 2 Monte Carlo, Fig. 14, Excel, and the
        web calculator), ``"rounded_1dp"`` (1-decimal rounding), or ``"raw"``
        (unrounded float threshold comparison).
    """
    _validate_classify_mode(classify_on)
    r0_v = _validate_scalar_finite("r0", r0)
    if not (R0_MIN <= r0_v <= R0_MAX):
        raise ValueError(f"r0 must lie in [{R0_MIN}, {R0_MAX}], got {r0_v}.")
    h_v = _validate_scalar_finite("h_m", h_m)
    s_v = _validate_scalar_finite("s", s)
    th_v = _validate_scalar_finite("theta_deg", theta_deg)
    d_v = _validate_scalar_finite("d_m", d_m)
    gate_v = _validate_height_gate(height_gate_m)
    unprot_v = bool(unprotected_edge)

    f1 = float(f1_height(h_v, height_gate_m=gate_v))
    f2 = float(f2_surface(s_v))
    f3 = float(f3_slope(th_v))
    f4 = float(f4_edge(d_v, unprotected_mask=unprot_v))

    c_h = (W_H * f1) / NORM_DIVISOR
    c_s = (W_S * f2) / NORM_DIVISOR
    c_th = (W_THETA * f3) / NORM_DIVISOR
    c_d = (W_D * f4) / NORM_DIVISOR
    c_hs = (W_HS * f1 * f2) / NORM_DIVISOR
    c_hth = (W_HTH * f1 * f3) / NORM_DIVISOR
    c_sd = (W_SD * f2 * f4) / NORM_DIVISOR
    c_inter = c_hs + c_hth + c_sd

    phi = c_h + c_s + c_th + c_d + c_inter
    r_eceri = r0_v * (1.0 + phi)
    r_rounded = round(r_eceri, 1)

    reba_lvl = action_level_index(r0_v, classify_on=classify_on)
    eceri_lvl = action_level_index(r_eceri, classify_on=classify_on)
    reba_band = ACTION_LEVEL_NAMES[reba_lvl]
    eceri_band = ACTION_LEVEL_NAMES[eceri_lvl]

    # Because every interaction weight (0.05, 0.10, 0.05) is strictly smaller
    # than each constituent main-effect weight (0.20, 0.30) and f_i in [0, 1],
    # the largest additive driver is guaranteed to be a primary physical factor.
    if phi <= 1e-12:
        dom = "None"
        tied_factors: tuple[str, ...] = ()
        dom_display = "None"
    else:
        driver_pairs = (
            ("Height", c_h),
            ("Slope", c_th),
            ("Edge", c_d),
            ("Surface", c_s),
        )
        max_contrib = max(val for _, val in driver_pairs)
        tied_factors = tuple(name for name, val in driver_pairs if abs(val - max_contrib) <= 1e-12)
        dom = tied_factors[0]
        dom_display = f"{' / '.join(tied_factors)} (Tie)" if len(tied_factors) > 1 else dom

    rec = get_control_recommendation(eceri_band, dom)
    control_text = rec["recommended_control"]
    if len(tied_factors) > 1:
        others = ", ".join(tied_factors[1:])
        control_text = f"{control_text} [Tied driver: also review {others} controls]"

    return ECERIResult(
        r0=r0_v,
        h_m=h_v,
        s=s_v,
        theta_deg=th_v,
        d_m=d_v,
        unprotected_edge=unprot_v,
        height_gate_m=gate_v,
        classify_on=classify_on,
        f1=f1,
        f2=f2,
        f3=f3,
        f4=f4,
        c_height=c_h,
        c_surface=c_s,
        c_slope=c_th,
        c_edge=c_d,
        c_inter_hs=c_hs,
        c_inter_hth=c_hth,
        c_inter_sd=c_sd,
        c_interactions=c_inter,
        phi=phi,
        phi_pct=phi * 100.0,
        r_eceri=r_eceri,
        r_eceri_rounded_1dp=r_rounded,
        reba_level=reba_lvl,
        eceri_level=eceri_lvl,
        reba_band=reba_band,
        eceri_band=eceri_band,
        reclassified_up=(eceri_lvl > reba_lvl),
        dominant_factor=dom,
        tied_dominant_factors=tied_factors,
        dominant_factor_display=dom_display,
        control_priority=rec["priority"],
        control_emphasis=rec["emphasis"],
        recommended_control=control_text,
    )


def compute_eceri_batch(
    r0: float | np.ndarray,
    h_m: float | np.ndarray,
    s: float | np.ndarray,
    theta_deg: float | np.ndarray,
    d_m: float | np.ndarray,
    *,
    unprotected_mask: bool | np.ndarray | None = None,
    height_gate_m: float = 0.0,
    classify_on: ClassifyMode = "rounded_int",
) -> dict[str, np.ndarray]:
    """Vectorized exact ECERI evaluation across arbitrary broadcastable NumPy arrays."""
    _validate_classify_mode(classify_on)
    gate_v = _validate_height_gate(height_gate_m)

    r0_arr = _validate_array_finite("r0", r0)
    if np.any((r0_arr < R0_MIN) | (r0_arr > R0_MAX)):
        raise ValueError(f"All r0 values must lie in [{R0_MIN}, {R0_MAX}].")

    h_arr = _validate_array_finite("h_m", h_m)
    s_arr = _validate_array_finite("s", s)
    th_arr = _validate_array_finite("theta_deg", theta_deg)
    d_arr = _validate_array_finite("d_m", d_m)

    if unprotected_mask is None:
        r0_b, h_b, s_b, th_b, d_b = np.broadcast_arrays(r0_arr, h_arr, s_arr, th_arr, d_arr)
        unprot_b = np.ones(r0_b.shape, dtype=bool)
    else:
        mask_arr = np.asarray(unprotected_mask, dtype=bool)
        r0_b, h_b, s_b, th_b, d_b, unprot_b = np.broadcast_arrays(
            r0_arr, h_arr, s_arr, th_arr, d_arr, mask_arr
        )

    f1 = f1_height(h_b, height_gate_m=gate_v)
    f2 = f2_surface(s_b)
    f3 = f3_slope(th_b)
    f4 = f4_edge(d_b, unprotected_mask=unprot_b)

    c_h = (W_H * f1) / NORM_DIVISOR
    c_s = (W_S * f2) / NORM_DIVISOR
    c_th = (W_THETA * f3) / NORM_DIVISOR
    c_d = (W_D * f4) / NORM_DIVISOR
    c_hs = (W_HS * f1 * f2) / NORM_DIVISOR
    c_hth = (W_HTH * f1 * f3) / NORM_DIVISOR
    c_sd = (W_SD * f2 * f4) / NORM_DIVISOR
    c_inter = c_hs + c_hth + c_sd

    phi = c_h + c_s + c_th + c_d + c_inter
    r_eceri = r0_b * (1.0 + phi)
    r_rounded = np.round(r_eceri, 1)

    reba_lvl = action_level_index_vec(r0_b, classify_on=classify_on)
    eceri_lvl = action_level_index_vec(r_eceri, classify_on=classify_on)

    band_lut = np.array(ACTION_LEVEL_NAMES, dtype=object)
    reba_band = band_lut[reba_lvl]
    eceri_band = band_lut[eceri_lvl]

    stacked = np.stack([c_h, c_th, c_d, c_s], axis=0)
    max_vals = np.max(stacked, axis=0)
    dom_idx = np.argmax(stacked, axis=0)
    factor_lut = np.array(FACTOR_LABELS, dtype=object)
    dom_factor = np.where(phi <= 1e-12, "None", factor_lut[dom_idx])

    # Build tie-aware display labels matching scalar compute_eceri()
    dom_display = np.empty(phi.shape, dtype=object)
    for idx in np.ndindex(phi.shape):
        if float(phi[idx]) <= 1e-12:
            dom_display[idx] = "None"
        else:
            mval = float(max_vals[idx])
            leaders = [
                FACTOR_LABELS[k]
                for k in range(4)
                if abs(float(stacked[(k,) + idx]) - mval) <= 1e-12
            ]
            dom_display[idx] = f"{' / '.join(leaders)} (Tie)" if len(leaders) > 1 else leaders[0]

    return {
        "f1": f1,
        "f2": f2,
        "f3": f3,
        "f4": f4,
        "c_height": c_h,
        "c_surface": c_s,
        "c_slope": c_th,
        "c_edge": c_d,
        "c_inter_hs": c_hs,
        "c_inter_hth": c_hth,
        "c_inter_sd": c_sd,
        "c_interactions": c_inter,
        "phi": phi,
        "phi_pct": phi * 100.0,
        "r_eceri": r_eceri,
        "r_eceri_rounded_1dp": r_rounded,
        "reba_level": reba_lvl,
        "eceri_level": eceri_lvl,
        "reba_band": reba_band,
        "eceri_band": eceri_band,
        "reclassified_up": eceri_lvl > reba_lvl,
        "dominant_factor": dom_factor,
        "dominant_factor_display": dom_display,
    }
