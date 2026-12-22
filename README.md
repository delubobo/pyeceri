# pyeceri

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![DOI: 10.1016/j.jsr.2026.04.014](https://img.shields.io/badge/Paper%20DOI-10.1016%2Fj.jsr.2026.04.014-8C1D40.svg)](https://doi.org/10.1016/j.jsr.2026.04.014)

**Open-source Python reference implementation of the Elevated Construction Ergonomic Risk Index (ECERI).**

- **Accepted Manuscript, Field Toolkit & Web Calculator:** [https://roylanuzoma.com/eceri/](https://roylanuzoma.com/eceri/)
- **Published Journal Article:** Lan, R., & Awolusi, I. (2026). *ECERI: A context-aware extension of REBA for elevated construction ergonomic risk*. *Journal of Safety Research*, 97, 509-532. https://doi.org/10.1016/j.jsr.2026.04.014

Standard postural screening tools like REBA evaluate joint angles on flat, stable floors. On a pitched roof, narrow steel flange, or unprotected slab perimeter, workers stiffen trunk posture, shift balance away from fall edges, and fight unstable footing. **ECERI** extends baseline REBA with a bounded, field-measurable contextual risk amplification factor validated across theoretical analysis, Monte Carlo simulation ($n = 5{,}000$), and an expert pilot panel.

---

## 30-Second Quickstart

Install from PyPI or directly from GitHub:

```bash
pip install pyeceri
# or install directly from GitHub:
pip install git+https://github.com/delubobo/pyeceri.git
```

Evaluate a task in three lines of Python (reproducing the published *JSR* 2026 Fig. 14 worked example):

```python
from pyeceri import compute_eceri

res = compute_eceri(r0=7, h_m=10.0, s=1, theta_deg=20.0, d_m=1.4)
print(f"Phi={res.phi_pct:.1f}%, ECERI={res.r_eceri_rounded_1dp:.1f} ({res.eceri_band}), Driver={res.dominant_factor}")
# Output: Phi=13.9%, ECERI=8.0 (High), Driver=Height
```

Run the built-in CLI directly from your terminal:

```bash
pyeceri demo
pyeceri calc --r0 7 --h 10 --s 1 --theta 20 --d 1.4
pyeceri score tasks.csv --out scored_tasks.csv
```

*(In a source checkout of this repository, you can test batch scoring directly on `examples/sample_tasks.csv`.)*

---

## Mathematical Formulation

`pyeceri` implements Equations (1) through (6) of Lan & Awolusi (2026) with exact floating-point parity across scalar Python, vectorized NumPy, CLI batch scoring, and the companion Excel JHA workbook:

$$R_{\text{ECERI}} = R_0 \left(1 + \Phi(\mathbf{x})\right)$$

where $R_{\text{ECERI}}$ is the Elevated Construction Ergonomic Risk Index (dimensionless), $R_0 \in [1, 15]$ is the flat-ground postural REBA score (dimensionless), and $\Phi(\mathbf{x}) \in [0, 0.40]$ is the bounded contextual risk amplification factor (dimensionless) over the field context vector $\mathbf{x} = (h, s, \theta, d)$.

$$\Phi(\mathbf{x}) = \frac{1}{3}\Big(w_1 f_1(h) + w_2 f_2(s) + w_3 f_3(\theta) + w_4 f_4(d) + w_{12} f_1(h)f_2(s) + w_{13} f_1(h)f_3(\theta) + w_{24} f_2(s)f_4(d)\Big)$$

where the four normalized contextual amplifiers and seven published weights are defined as:

- $f_1(h) = \left(\min(\max(h, 0), 30) / 30\right)^{0.8}$ with $w_1 = 0.30$ for working height $h \ge 0$ (m).
- $f_2(s) = \min(\max(s, 0), 3) / 3$ with $w_2 = 0.20$ for ordinal surface condition $s \in [0, 3]$ (dimensionless).
- $f_3(\theta) = \left(\min(\max(\theta, 0), 45) / 45\right)^{1.2}$ with $w_3 = 0.30$ for surface slope angle $\theta \in [0, 45]$ (deg).
- $f_4(d) = 1 - \left(\min(\max(d, 0), 3) / 3\right)^{0.7}$ with $w_4 = 0.20$ for horizontal distance $d \in [0, 3]$ (m) to the nearest unprotected fall edge or opening.
- Pairwise interaction weights are $w_{12} = 0.05$ (Height $\times$ Surface), $w_{13} = 0.10$ (Height $\times$ Slope), and $w_{24} = 0.05$ (Surface $\times$ Edge). Because $\sum w = 1.20$ and the normalization divisor is $3.0$, $\Phi(\mathbf{x})$ is strictly bounded on $[0.00, 0.40]$.

### Published Worked Example Verification (*JSR* 2026, Fig. 14, p. 528)

For a roofing task with baseline REBA $R_0 = 7$, working height $h = 10\text{ m}$, Fair surface condition $s = 1$, roof slope $\theta = 20^\circ$, and unprotected edge proximity $d = 1.4\text{ m}$:

| Component | Exact Value | Rounded Paper Value |
| :--- | :---: | :---: |
| Working Height (`HF`) | `4.152%` | `4.2 pp` |
| Slope Angle (`SLF`) | `3.779%` | `3.8 pp` |
| Edge Proximity (`EPF`) | `2.756%` | `2.8 pp` |
| Surface Condition (`SF`) | `2.222%` | `2.2 pp` |
| Pairwise Interactions (`HS + HSlope + SE`) | `0.983%` | `1.0 pp` |
| **Total Amplification $\Phi(\mathbf{x})$** | **`13.8935%`** | **`13.9%`** |
| **Final ECERI Score $R_{\text{ECERI}}$** | **`7.9725`** | **`8.0` (High Risk)** |

### Action-Band Classification & Rounding Option

ECERI retains the five standard integer REBA action bands: Negligible (`1`), Low (`2 to 3`), Medium (`4 to 7`), High (`8 to 10`), and Very High (`11+`). Because whole-number rounding (half-away-from-zero) reproduces all four *JSR* 2026 Table 5 domain transition rates (`26.7%` roofing, `13.3%` steel, scaffolding, and aerial lift), aligns with the `n = 5,000` Tier 2 reclassification rate (`25.3%` vs. `25.1%`), matches Fig. 14 (`7.9725 -> 8 High`), and matches both the companion Excel workbook and interactive web calculator, `pyeceri` sets `classify_on="rounded_int"` by default. Researchers who prefer 1-decimal or strict unrounded floating-point thresholds can pass `classify_on="rounded_1dp"` or `classify_on="raw"`.

Similarly, `height_gate_m` defaults to `0.0` for standalone formula parity with Equations (1) through (6). Pass `height_gate_m=1.8288` to zero out `f1(h)` below the OSHA 6 ft fall-protection threshold, and pass `unprotected_edge=False` whenever compliant guardrails or rated covers remove fall-edge exposure (`f4 = 0`).

---

## Core Capabilities

### 1. Vectorized Batch Scoring (NumPy, CSV, and Pandas)

Score pose-estimation frames, wearable-IMU windows, or Job Hazard Analysis (JHA) spreadsheets at scale:

```python
import numpy as np
from pyeceri import compute_eceri_batch, score_csv

batch = compute_eceri_batch(
    r0=np.array([7, 8, 9]),
    h_m=np.array([10.0, 9.5, 18.5]),
    s=np.array([1, 2, 2]),
    theta_deg=np.array([20.0, 33.7, 0.0]),
    d_m=np.array([1.4, 0.6, 0.2]),
)
print(batch["r_eceri_rounded_1dp"], batch["eceri_band"])

rows = score_csv("examples/sample_tasks.csv", output_path="scored_tasks.csv")
```

With optional pandas support (`pip install "pyeceri[pandas]"`), use `score_dataframe(df)` directly on a `pandas.DataFrame`.

### 2. Reproducible Tier 2 Monte Carlo Simulator

Replicate the published `n = 5,000` stochastic scenario design (Section 4.2.2.1, Eqs. 12 to 14):

```python
from pyeceri import simulate_tier2_scenarios, summarize_simulation

sim = simulate_tier2_scenarios(n=5000, seed=42)
summary = summarize_simulation(sim)
print(summary["phi_mean_pct"], summary["phi_sd_pct"], summary["reclassified_up_pct"])
```

### 3. Verbatim Field Tables & OSHA Subpart L / M / R Helpers

- `SURFACE_CONDITION_SCALE` and `describe_surface_condition(s)`: Verbatim Table 2 ordinal rubric (`0 = Optimal`, `1 = Fair`, `2 = Challenging`, `3 = Hazardous`).
- `CONTROL_MAPPING_MATRIX` and `get_control_recommendation(band, dominant_factor)`: Verbatim Table 9 hierarchy-of-controls recommendations mapped to the dominant physical risk factor (with co-leader tie flagging when main contributors tie).
- `classify_osha_trigger(...)` and `is_guardrail_compliant(top_rail_height_m)`: Standalone OSHA 29 CFR 1926 fall-hazard review utilities across Subpart M (`>= 6 ft` / `1.8288 m` general & roofing, `> 4:12` / `18.4349 deg` steep roof, `42 +/- 3 in` guardrail window), Subpart L (`> 10 ft` / `3.0480 m` scaffolds), and Subpart R (`> 15 ft` / `4.5720 m` steel erection).

---

## Companion Field Artifacts (`examples/`)

- **`examples/ECERI_JHA_Calculator.xlsx`**: Macro-free 3-sheet Excel workbook containing live ECERI formulas (verified to `< 1e-12` parity against `pyeceri`), strict incomplete-input blocking, conditional action-band formatting, active input dropdown validations, live `classify_on` and OSHA 6 ft height-gate toggles, a live Metric / U.S. Imperial unit selector, a 4-row modeled mitigation what-if table, a horizontal decomposition chart, printable JHA sign-off block, OSHA Subpart L/M/R review prompts, and passwordless formula-cell protection (cream input cells unlocked and selectable).
- **`examples/ECERI_Field_Reference_Sheet.pdf`**: Printable two-sided US Letter (`8.5 x 11 in`) sheet. The front is for use on site: a fall-protection check, a measuring diagram with boxes to write in, metric and U.S. customary scales for each condition (main effects only), the Table 2 surface ratings, the Table 9 controls, and a QR code to the web calculator. The back gives the equations, the Fig. 14 worked example, OSHA Subpart L/M/R review prompts, and a QR code to the paper.

### Scope and Safety Notice

`pyeceri` and its companion field sheets and workbooks are author-built research instruments implementing the published ECERI equations (Lan & Awolusi, 2026). They are open for research replication, classroom instruction, and pilot evaluation by safety managers; they support supplemental ergonomic risk screening and do not replace site-specific Job Hazard Analysis (JHA) procedures, existing safety management tools, or competent-person fall-protection inspections. A low ECERI score never clears an unprotected fall hazard; fall protection compliance must always be verified independently under OSHA 29 CFR 1926 Subparts L (scaffolds), M (general fall protection and roofing), and R (steel erection).

---

## How to Cite

GitHub renders machine-readable citations directly from [`CITATION.cff`](CITATION.cff). ECERI was introduced and tested in the paper below. If you use `pyeceri` in a publication, report, course or software, use this reference:

### BibTeX

```bibtex
@article{Lan2026ECERI,
  author  = {Lan, Roy and Awolusi, Ibukun},
  title   = {ECERI: A context-aware extension of REBA for elevated construction ergonomic risk},
  journal = {Journal of Safety Research},
  volume  = {97},
  pages   = {509--532},
  year    = {2026},
  doi     = {10.1016/j.jsr.2026.04.014},
  url     = {https://doi.org/10.1016/j.jsr.2026.04.014}
}
```

### ASCE Style

Lan, R., and I. Awolusi. 2026. "ECERI: A context-aware extension of REBA for elevated construction ergonomic risk." *J. Saf. Res.* 97: 509-532. https://doi.org/10.1016/j.jsr.2026.04.014.

### APA 7th Edition

Lan, R., & Awolusi, I. (2026). ECERI: A context-aware extension of REBA for elevated construction ergonomic risk. *Journal of Safety Research*, 97, 509-532. https://doi.org/10.1016/j.jsr.2026.04.014

---

## License

Released under the [MIT License](LICENSE). Copyright (c) 2026 Roy U. Lan and Ibukun G. Awolusi.
