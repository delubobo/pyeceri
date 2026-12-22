"""Unit tests for OSHA 29 CFR 1926 Subpart M/R helpers and Tier 2 Monte Carlo simulator."""
from __future__ import annotations

import numpy as np
import pytest

from pyeceri import (
    OSHA_GENERAL_FALL_M,
    OSHA_GUARDRAIL_MAX_M,
    OSHA_GUARDRAIL_MIN_M,
    OSHA_SCAFFOLD_FALL_M,
    OSHA_STEEL_FALL_M,
    OSHA_STEEP_SLOPE_DEG,
    classify_osha_trigger,
    is_guardrail_compliant,
    simulate_tier2_scenarios,
    summarize_simulation,
)


def test_osha_constants_and_guardrail_window() -> None:
    """Verify exact OSHA metric constants and 42 in +/- 3 in compliance window."""
    assert OSHA_GENERAL_FALL_M == pytest.approx(1.8288, abs=1e-6)
    assert OSHA_SCAFFOLD_FALL_M == pytest.approx(3.0480, abs=1e-6)
    assert OSHA_STEEL_FALL_M == pytest.approx(4.5720, abs=1e-6)
    assert OSHA_GUARDRAIL_MIN_M == pytest.approx(0.9906, abs=1e-6)
    assert OSHA_GUARDRAIL_MAX_M == pytest.approx(1.1430, abs=1e-6)
    assert OSHA_STEEP_SLOPE_DEG == pytest.approx(18.4349488, abs=1e-5)

    assert is_guardrail_compliant(1.0668) is True
    assert is_guardrail_compliant(0.9906) is True
    assert is_guardrail_compliant(1.1430) is True
    assert is_guardrail_compliant(0.95) is False
    assert is_guardrail_compliant(1.20) is False

    with pytest.raises(ValueError):
        is_guardrail_compliant(float("nan"))


def test_osha_subpart_l_m_and_r_classification() -> None:
    """Verify OSHA Subpart L, M, and R review prompts across representative work zones."""
    gnd = classify_osha_trigger(1.2, 0.0, 0.2, "concrete_slab", False, False)
    assert gnd["osha_triggered"] is False
    assert gnd["clauses"] == []

    # Hole cover applies even below 6 ft under 1926.501(b)(4)(ii)/(iii)
    low_hole = classify_osha_trigger(1.2, 0.0, 0.5, "concrete_slab", True, False)
    assert "29 CFR 1926.501(b)(4)" in low_hole["clauses"]

    steep = classify_osha_trigger(6.0, 26.57, 2.5, "pitched_roof", False, False)
    assert steep["osha_triggered"] is True
    assert "29 CFR 1926.501(b)(11)" in steep["clauses"]

    low_open = classify_osha_trigger(6.0, 10.0, 0.5, "roof_low", True, False)
    assert "29 CFR 1926.501(b)(4)" in low_open["clauses"]
    assert "29 CFR 1926.501(b)(10)" in low_open["clauses"]
    assert any("warning-line +" in c for c in low_open["recommended_controls"])

    # Steel erection uses STRICT > 15 ft (4.5720 m) under 1926.760(a)(1)
    steel_at_15ft = classify_osha_trigger(4.5720, 0.0, 0.4, "steel_erection", False, False)
    assert "29 CFR 1926.760(a)(1)" not in steel_at_15ft["clauses"]
    assert "Subpart R" in steel_at_15ft["primary_clause"]

    steel_high = classify_osha_trigger(10.0, 0.0, 0.4, "steel_erection", False, False)
    assert "29 CFR 1926.760(a)(1)" in steel_high["clauses"]
    assert "29 CFR 1926.501(b)(1)" not in steel_high["clauses"]

    # Scaffolds use Subpart L (> 10 ft = 3.0480 m) under 1926.451(g)
    scaff_at_10ft = classify_osha_trigger(3.0480, 0.0, 0.4, "scaffold", False, False)
    assert "29 CFR 1926.451(g)" not in scaff_at_10ft["clauses"]
    scaff_high = classify_osha_trigger(5.0, 0.0, 0.4, "scaffold", False, False)
    assert "29 CFR 1926.451(g)" in scaff_high["clauses"]

    # Unprotected deck > 3 m from edge must NOT be labeled Protected
    unprot_far = classify_osha_trigger(8.0, 0.0, 3.5, "concrete_slab", False, False)
    assert unprot_far["osha_triggered"] is True
    assert "Protected" not in unprot_far["primary_clause"]

    protected_int = classify_osha_trigger(8.0, 0.0, 0.5, "concrete_slab", False, True)
    assert protected_int["osha_triggered"] is False
    assert "Guarded" in protected_int["primary_clause"]


def test_tier2_monte_carlo_reproducibility_and_published_moments() -> None:
    """Verify seeded Tier 2 Monte Carlo determinism and alignment with JSR 2026 Sec. 4.2.2.1."""
    sim1 = simulate_tier2_scenarios(n=5000, seed=42)
    sim2 = simulate_tier2_scenarios(n=5000, seed=42)

    assert np.array_equal(sim1["phi"], sim2["phi"])
    assert np.array_equal(sim1["r_eceri"], sim2["r_eceri"])
    assert float(np.min(sim1["phi"])) >= 0.0
    assert float(np.max(sim1["phi"])) <= 0.40 + 1e-15

    summary = summarize_simulation(sim1)
    assert summary["n_scenarios"] == 5000
    # Published Tier 2 benchmark: mean ~14.1%, SD ~4.7%, upward reclassification ~25.1%
    assert 13.5 <= summary["phi_mean_pct"] <= 14.7
    assert 4.3 <= summary["phi_sd_pct"] <= 5.3
    assert 23.0 <= summary["reclassified_up_pct"] <= 27.5
    assert summary["phi_max_pct"] <= 40.0
    assert sum(summary["dominant_factor_share_pct"].values()) == pytest.approx(100.0, abs=0.2)

    # Fixed scalar r0 check and invalid n check
    sim_fixed = simulate_tier2_scenarios(n=100, seed=7, r0=7.0)
    assert np.all(sim_fixed["r0"] == 7.0)

    with pytest.raises(ValueError):
        simulate_tier2_scenarios(n=0)
