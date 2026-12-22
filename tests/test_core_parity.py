"""Unit tests verifying mathematical parity, bounds, monotonicity, and validation."""
from __future__ import annotations

import math

import numpy as np
import pytest

from pyeceri import (
    CONTROL_MAPPING_MATRIX,
    PHI_MAX,
    SURFACE_CONDITION_SCALE,
    action_level_index,
    action_level_name,
    compute_eceri,
    describe_surface_condition,
    f1_height,
    f2_surface,
    f3_slope,
    f4_edge,
    get_control_recommendation,
)


def test_jsr2026_fig14_worked_example_exact_parity() -> None:
    """Verify exact numerical parity with Lan & Awolusi (2026) JSR Fig. 14 & Sec. 6.2.1."""
    res = compute_eceri(r0=7.0, h_m=10.0, s=1.0, theta_deg=20.0, d_m=1.4)

    # Headline amplification and score
    assert res.phi == pytest.approx(0.138935, abs=1e-6)
    assert round(res.phi_pct, 1) == 13.9
    assert res.r_eceri == pytest.approx(7.972545, abs=1e-5)
    assert res.r_eceri_rounded_1dp == 8.0

    # Exact additive factor decomposition (Section 6.2.1)
    assert round(res.c_height * 100.0, 3) == 4.152
    assert round(res.c_slope * 100.0, 3) == 3.779
    assert round(res.c_edge * 100.0, 3) == 2.756
    assert round(res.c_surface * 100.0, 3) == 2.222
    assert round(res.c_interactions * 100.0, 3) == 0.983
    assert sum(
        [
            res.c_height,
            res.c_slope,
            res.c_edge,
            res.c_surface,
            res.c_inter_hs,
            res.c_inter_hth,
            res.c_inter_sd,
        ]
    ) == pytest.approx(res.phi, abs=1e-15)

    # Default classify_on="rounded_int" matches Table 5 and Fig. 14 (7.9725 -> 8 High)
    assert res.classify_on == "rounded_int"
    assert res.reba_band == "Medium"
    assert res.eceri_band == "High"
    assert res.reclassified_up is True
    assert res.dominant_factor == "Height"
    assert res.control_priority == "Immediate Intervention Required"
    assert res.recommended_control == "Install temporary work platforms or scissor lifts"


def test_jsr2026_table5_domain_transition_rates() -> None:
    """Verify default rounded_int reproduces all four JSR 2026 Table 5 transition rates."""
    domains = [
        ("Roofing", 8.0, 2.0, 30.0, 1.0, 4 / 15),       # 26.7% (REBA 3, 7, 9, 10)
        ("Steel", 25.0, 1.0, 5.0, 1.5, 2 / 15),         # 13.3% (REBA 7, 10)
        ("Scaffolding", 12.0, 2.0, 0.0, 0.8, 2 / 15),   # 13.3% (REBA 7, 10)
        ("Aerial Lift", 15.0, 0.0, 0.0, 0.5, 2 / 15),   # 13.3% (REBA 7, 10)
    ]
    for _, h, s, th, d, expected_rate in domains:
        up = sum(1 for r0 in range(1, 16) if compute_eceri(float(r0), h, s, th, d).reclassified_up)
        assert up / 15.0 == pytest.approx(expected_rate, abs=1e-12)

    # Half-away-from-zero boundary check without double-rounding (7.45 -> 7, 7.5 -> 8, 10.5 -> 11)
    assert action_level_name(7.45, classify_on="rounded_int") == "Medium"
    assert action_level_name(7.5, classify_on="rounded_int") == "High"
    assert action_level_name(10.5, classify_on="rounded_int") == "Very High"


def test_classify_on_raw_mode_strict_threshold() -> None:
    """Verify classify_on='raw' uses strict unrounded float comparison."""
    res_raw = compute_eceri(
        r0=7.0, h_m=10.0, s=1.0, theta_deg=20.0, d_m=1.4, classify_on="raw"
    )
    assert res_raw.r_eceri < 8.0
    assert res_raw.r_eceri_rounded_1dp == 8.0
    assert res_raw.eceri_level == 2
    assert res_raw.eceri_band == "Medium"
    assert res_raw.reclassified_up is False


def test_f4_sign_and_parenthesis_lock() -> None:
    """Confirm f4(d) = 1 - (d/3)^0.7 rather than (1 - d/3)^0.7."""
    val = float(f4_edge(1.4))
    expected = 1.0 - (1.4 / 3.0) ** 0.7
    wrong_formula = (1.0 - 1.4 / 3.0) ** 0.7
    assert val == pytest.approx(expected, abs=1e-15)
    assert abs(val - wrong_formula) > 0.15


def test_exact_corner_bounds_and_clipping() -> None:
    """Verify exact [0.0, 0.40] amplification bounds and out-of-range clipping."""
    zero = compute_eceri(r0=5.0, h_m=0.0, s=0.0, theta_deg=0.0, d_m=3.0)
    assert zero.phi == pytest.approx(0.0, abs=1e-15)
    assert zero.r_eceri == pytest.approx(5.0, abs=1e-15)
    assert zero.dominant_factor == "None"
    assert zero.reclassified_up is False

    worst = compute_eceri(r0=10.0, h_m=30.0, s=3.0, theta_deg=45.0, d_m=0.0)
    assert PHI_MAX == pytest.approx(0.40, abs=1e-15)
    assert worst.phi == pytest.approx(0.40, abs=1e-15)
    assert worst.r_eceri == pytest.approx(14.0, abs=1e-15)
    assert worst.eceri_band == "Very High"
    assert worst.dominant_factor == "Height"
    assert worst.tied_dominant_factors == ("Height", "Slope")
    assert worst.dominant_factor_display == "Height / Slope (Tie)"
    assert "also review Slope controls" in worst.recommended_control

    # Clipped below lower bounds and above upper bounds
    clipped_low = compute_eceri(r0=5.0, h_m=-12.0, s=-2.0, theta_deg=-15.0, d_m=9.0)
    assert clipped_low.phi == pytest.approx(0.0, abs=1e-15)

    clipped_high = compute_eceri(r0=10.0, h_m=150.0, s=9.0, theta_deg=85.0, d_m=-5.0)
    assert clipped_high.phi == pytest.approx(0.40, abs=1e-15)


def test_exhaustive_grid_and_random_monotonicity() -> None:
    """Verify strict monotonicity across h, s, theta (increasing) and d (decreasing)."""
    h_grid = np.linspace(0.0, 30.0, 7)
    s_grid = np.array([0.0, 1.0, 2.0, 3.0])
    th_grid = np.linspace(0.0, 45.0, 7)
    d_grid = np.linspace(0.0, 3.0, 7)

    # Monotone increasing in h
    for s in (0.0, 2.0):
        for th in (0.0, 25.0):
            phis = [compute_eceri(6.0, float(h), s, th, 1.0).phi for h in h_grid]
            assert all(phis[i] < phis[i + 1] for i in range(len(phis) - 1))

    # Monotone increasing in s
    for h in (0.0, 15.0):
        for d in (0.5, 3.0):
            phis = [compute_eceri(6.0, h, float(s), 15.0, d).phi for s in s_grid]
            assert all(phis[i] < phis[i + 1] for i in range(len(phis) - 1))

    # Monotone increasing in theta
    for h in (0.0, 15.0):
        phis = [compute_eceri(6.0, h, 1.0, float(th), 1.5).phi for th in th_grid]
        assert all(phis[i] < phis[i + 1] for i in range(len(phis) - 1))

    # Monotone decreasing in edge distance d
    for s in (0.0, 3.0):
        phis = [compute_eceri(6.0, 10.0, s, 10.0, float(d)).phi for d in d_grid]
        assert all(phis[i] > phis[i + 1] for i in range(len(phis) - 1))

    # Randomized superadditivity / interaction check (n = 200 draws)
    rng = np.random.default_rng(12345)
    for _ in range(200):
        r0 = float(rng.uniform(1.0, 15.0))
        h = float(rng.uniform(0.0, 30.0))
        s = float(rng.uniform(0.0, 3.0))
        th = float(rng.uniform(0.0, 45.0))
        d = float(rng.uniform(0.0, 3.0))
        res = compute_eceri(r0, h, s, th, d)
        assert 0.0 <= res.phi <= 0.40 + 1e-15
        assert res.c_inter_hs >= 0.0
        assert res.c_inter_hth >= 0.0
        assert res.c_inter_sd >= 0.0
        assert res.r_eceri >= r0 - 1e-15


def test_height_gate_and_protected_edge_behavior() -> None:
    """Verify OSHA 6 ft height gate and compliant guardrail edge protection."""
    gated_below = compute_eceri(7.0, 1.5, 1.0, 0.0, 3.0, height_gate_m=1.8288)
    assert gated_below.f1 == 0.0
    assert gated_below.c_height == 0.0
    assert gated_below.c_inter_hs == 0.0

    gated_at = compute_eceri(7.0, 1.8288, 1.0, 0.0, 3.0, height_gate_m=1.8288)
    assert gated_at.f1 > 0.0
    assert gated_at.c_height > 0.0

    unprot = compute_eceri(7.0, 10.0, 2.0, 0.0, 0.3, unprotected_edge=True)
    prot = compute_eceri(7.0, 10.0, 2.0, 0.0, 0.3, unprotected_edge=False)
    assert prot.f4 == 0.0
    assert prot.c_edge == 0.0
    assert prot.c_inter_sd == 0.0
    assert unprot.r_eceri > prot.r_eceri


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(r0=0.5, h_m=5.0, s=1.0, theta_deg=0.0, d_m=1.0),
        dict(r0=15.5, h_m=5.0, s=1.0, theta_deg=0.0, d_m=1.0),
        dict(r0=float("nan"), h_m=5.0, s=1.0, theta_deg=0.0, d_m=1.0),
        dict(r0=float("inf"), h_m=5.0, s=1.0, theta_deg=0.0, d_m=1.0),
        dict(r0=7.0, h_m=float("nan"), s=1.0, theta_deg=0.0, d_m=1.0),
        dict(r0=7.0, h_m=5.0, s=float("inf"), theta_deg=0.0, d_m=1.0),
        dict(r0=7.0, h_m=5.0, s=1.0, theta_deg=float("-inf"), d_m=1.0),
        dict(r0=7.0, h_m=5.0, s=1.0, theta_deg=0.0, d_m=float("nan")),
        dict(r0=True, h_m=5.0, s=1.0, theta_deg=0.0, d_m=1.0),
        dict(r0=7.0, h_m=5.0, s=1.0, theta_deg=0.0, d_m=1.0, height_gate_m=-1.0),
        dict(r0=7.0, h_m=5.0, s=1.0, theta_deg=0.0, d_m=1.0, classify_on="invalid"),
    ],
)
def test_strict_input_validation_errors(kwargs: dict) -> None:
    """Confirm out-of-range R0, NaN/Inf, negative gate, and bad modes raise ValueError."""
    with pytest.raises(ValueError):
        compute_eceri(**kwargs)


def test_action_levels_and_verbatim_tables() -> None:
    """Verify action-band edges and verbatim Table 2 and Table 9 lookups."""
    assert action_level_name(1.0) == "Negligible"
    assert action_level_name(2.0) == "Low"
    assert action_level_name(3.49) == "Low"
    assert action_level_name(3.5) == "Medium"
    assert action_level_name(3.94, classify_on="rounded_1dp") == "Low"
    assert action_level_name(3.96, classify_on="rounded_1dp") == "Medium"
    assert action_level_name(3.96, classify_on="raw") == "Low"
    assert action_level_index(11.0) == 4
    assert action_level_name(15.0) == "Very High"

    assert len(SURFACE_CONDITION_SCALE) == 4
    assert describe_surface_condition(0).label == "Optimal"
    assert describe_surface_condition(3).label == "Hazardous"
    assert "gaps > 25 mm" in describe_surface_condition(3).description

    assert len(CONTROL_MAPPING_MATRIX) == 5
    rec = get_control_recommendation("Very High", "Slope")
    assert rec["priority"] == "Stop Work; Re-engineer Task"
    assert rec["recommended_control"] == "Use remotely operated tools to avoid on-slope tasks"

    with pytest.raises(ValueError):
        get_control_recommendation("UnknownBand", "Height")
    with pytest.raises(ValueError):
        get_control_recommendation("High", "InvalidDriver")

    # Sub-factor scalar checks
    assert math.isclose(float(f1_height(30.0)), 1.0, abs_tol=1e-15)
    assert math.isclose(float(f2_surface(1.5)), 0.5, abs_tol=1e-15)
    assert math.isclose(float(f3_slope(45.0)), 1.0, abs_tol=1e-15)
