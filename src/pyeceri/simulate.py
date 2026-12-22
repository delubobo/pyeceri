"""Reproducible Tier 2 Monte Carlo scenario simulator for ECERI sensitivity and UQ.

Implements the exact empirical contextual input distributions published in:
  Lan, R., & Awolusi, I. (2026), Journal of Safety Research, 97, Section 4.2.2.1
  (Eqs. 12 to 14, default n = 5,000 scenarios):
    - Working Height h (m):   Lognormal(mu = 1.8, sigma = 0.7)  [median ~6.05 m]
    - Slope Angle theta (deg): Gamma(shape = 2.0, scale = 7.0)  [mean 14.0 deg]
    - Edge Proximity d (m):   Exponential(lambda = 1.0)         [mean 1.0 m]
    - Surface Condition s:    Discrete Uniform on {0, 1, 2, 3}
"""
from __future__ import annotations

from typing import Any

import numpy as np

from pyeceri.core import ClassifyMode, compute_eceri_batch

# Published Tier 2 Monte Carlo distribution parameters (JSR 2026, Eqs. 12 to 14)
TIER2_HEIGHT_LOGNORMAL_MU: float = 1.8
TIER2_HEIGHT_LOGNORMAL_SIGMA: float = 0.7
TIER2_SLOPE_GAMMA_SHAPE: float = 2.0
TIER2_SLOPE_GAMMA_SCALE: float = 7.0
TIER2_EDGE_EXP_RATE: float = 1.0


def simulate_tier2_scenarios(
    n: int = 5000,
    *,
    seed: int = 42,
    r0: float | np.ndarray | None = None,
    r0_low: int = 2,
    r0_high: int = 11,
    height_gate_m: float = 0.0,
    classify_on: ClassifyMode = "rounded_int",
) -> dict[str, np.ndarray]:
    """Generate and evaluate ``n`` Monte Carlo elevated work scenarios.

    Parameters
    ----------
    n:
        Number of synthetic elevated construction work states (default ``5000``).
    seed:
        Deterministic RNG seed for ``numpy.random.default_rng(seed)``.
    r0:
        Optional fixed baseline REBA score or array of length ``n``. When
        ``None``, discrete baseline REBA scores are drawn uniformly from
        ``[r0_low, r0_high]`` inclusive (default ``2`` to ``11``).
    r0_low, r0_high:
        Inclusive integer bounds used when ``r0 is None``.
    height_gate_m:
        Optional height activation threshold in meters (default ``0.0``).
    classify_on:
        ``"rounded_int"`` (default), ``"rounded_1dp"``, or ``"raw"``.
    """
    if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
        raise ValueError(f"n must be a positive integer, got {n!r}.")

    rng = np.random.default_rng(seed)
    h_m = rng.lognormal(
        mean=TIER2_HEIGHT_LOGNORMAL_MU,
        sigma=TIER2_HEIGHT_LOGNORMAL_SIGMA,
        size=n,
    )
    theta_deg = rng.gamma(
        shape=TIER2_SLOPE_GAMMA_SHAPE,
        scale=TIER2_SLOPE_GAMMA_SCALE,
        size=n,
    )
    d_m = rng.exponential(scale=1.0 / TIER2_EDGE_EXP_RATE, size=n)
    s = rng.integers(0, 4, size=n).astype(float)

    if r0 is None:
        if r0_low < 1 or r0_high > 15 or r0_low > r0_high:
            raise ValueError("r0_low and r0_high must satisfy 1 <= r0_low <= r0_high <= 15.")
        r0_arr = rng.integers(r0_low, r0_high + 1, size=n).astype(float)
    else:
        r0_arr = np.broadcast_to(np.asarray(r0, dtype=float), (n,)).copy()

    batch = compute_eceri_batch(
        r0=r0_arr,
        h_m=h_m,
        s=s,
        theta_deg=theta_deg,
        d_m=d_m,
        height_gate_m=height_gate_m,
        classify_on=classify_on,
    )
    return {
        "r0": r0_arr,
        "h_m": h_m,
        "s": s,
        "theta_deg": theta_deg,
        "d_m": d_m,
        **batch,
    }


def summarize_simulation(sim: dict[str, np.ndarray]) -> dict[str, Any]:
    """Compute concise summary statistics for a Tier 2 Monte Carlo run."""
    phi_pct = sim["phi_pct"]
    r_eceri = sim["r_eceri"]
    reba_lvl = sim["reba_level"]
    eceri_lvl = sim["eceri_level"]
    reup = sim["reclassified_up"]

    med_mask = reba_lvl == 2
    high_mask = reba_lvl == 3
    med_to_high = float(np.mean(eceri_lvl[med_mask] >= 3) * 100.0) if np.any(med_mask) else 0.0
    high_to_vhigh = float(np.mean(eceri_lvl[high_mask] >= 4) * 100.0) if np.any(high_mask) else 0.0

    dom_vals, dom_counts = np.unique(sim["dominant_factor"], return_counts=True)
    dom_shares = {
        str(k): round(float(c) / float(len(phi_pct)) * 100.0, 2)
        for k, c in zip(dom_vals.tolist(), dom_counts.tolist())
    }

    return {
        "n_scenarios": int(len(phi_pct)),
        "phi_mean_pct": float(np.mean(phi_pct)),
        "phi_sd_pct": float(np.std(phi_pct, ddof=1)),
        "phi_median_pct": float(np.median(phi_pct)),
        "phi_min_pct": float(np.min(phi_pct)),
        "phi_max_pct": float(np.max(phi_pct)),
        "r_eceri_mean": float(np.mean(r_eceri)),
        "reclassified_up_pct": float(np.mean(reup) * 100.0),
        "medium_to_high_pct": med_to_high,
        "high_to_very_high_pct": high_to_vhigh,
        "dominant_factor_share_pct": dom_shares,
    }
