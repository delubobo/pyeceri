"""Cross-interface parity tests: Scalar == NumPy == CSV == DataFrame == CLI == Excel (< 1e-12)."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from pyeceri import compute_eceri, compute_eceri_batch, score_csv, score_dataframe
from pyeceri.cli import main as cli_main

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_CSV = REPO_ROOT / "examples" / "sample_tasks.csv"
EXCEL_WORKBOOK = REPO_ROOT / "examples" / "ECERI_JHA_Calculator.xlsx"
EXCEL_ERROR_TOKENS = ("#REF!", "#NAME?", "#VALUE!", "#N/A", "#DIV/0!", "#NUM!")


def _load_sample_rows() -> list[dict[str, str]]:
    with SAMPLE_CSV.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def test_scalar_vs_vectorized_random_parity() -> None:
    """Assert scalar and vectorized NumPy APIs agree to < 1e-12 on 100 random states."""
    rng = np.random.default_rng(2026)
    n = 100
    r0 = rng.integers(1, 16, size=n).astype(float)
    h = rng.uniform(-2.0, 40.0, size=n)
    s = rng.uniform(-1.0, 4.0, size=n)
    th = rng.uniform(-5.0, 55.0, size=n)
    d = rng.uniform(-1.0, 5.0, size=n)
    unprot = rng.choice([True, False], size=n)

    for mode in ("rounded_1dp", "raw"):
        vec = compute_eceri_batch(r0, h, s, th, d, unprotected_mask=unprot, classify_on=mode)
        for i in range(n):
            sc = compute_eceri(
                float(r0[i]),
                float(h[i]),
                float(s[i]),
                float(th[i]),
                float(d[i]),
                unprotected_edge=bool(unprot[i]),
                classify_on=mode,
            )
            assert abs(float(vec["phi"][i]) - sc.phi) < 1e-12
            assert abs(float(vec["r_eceri"][i]) - sc.r_eceri) < 1e-12
            assert float(vec["r_eceri_rounded_1dp"][i]) == sc.r_eceri_rounded_1dp
            assert int(vec["eceri_level"][i]) == sc.eceri_level
            assert str(vec["eceri_band"][i]) == sc.eceri_band
            assert bool(vec["reclassified_up"][i]) == sc.reclassified_up
            assert str(vec["dominant_factor"][i]) == sc.dominant_factor


def test_cross_interface_parity_on_12_sample_tasks(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """Assert scalar == NumPy == score_csv == DataFrame == CLI == Excel (< 1e-12) on all 12 tasks."""
    raw_rows = _load_sample_rows()
    assert len(raw_rows) == 12

    # 1. Scalar reference
    scalar_refs = [
        compute_eceri(
            r0=float(r["r0"]),
            h_m=float(r["h_m"]),
            s=float(r["s"]),
            theta_deg=float(r["theta_deg"]),
            d_m=float(r["d_m"]),
            unprotected_edge=(r["unprotected_edge"].strip().lower() == "true"),
        )
        for r in raw_rows
    ]

    # 2. Vectorized NumPy
    vec = compute_eceri_batch(
        r0=np.array([float(r["r0"]) for r in raw_rows]),
        h_m=np.array([float(r["h_m"]) for r in raw_rows]),
        s=np.array([float(r["s"]) for r in raw_rows]),
        theta_deg=np.array([float(r["theta_deg"]) for r in raw_rows]),
        d_m=np.array([float(r["d_m"]) for r in raw_rows]),
        unprotected_mask=np.array([r["unprotected_edge"].strip().lower() == "true" for r in raw_rows]),
    )

    # 3. score_csv
    csv_out = tmp_path / "scored_by_api.csv"
    csv_rows = score_csv(SAMPLE_CSV, output_path=csv_out)
    assert csv_out.exists()

    # 4. CLI `pyeceri score`
    cli_out = tmp_path / "scored_by_cli.csv"
    rc = cli_main(["score", str(SAMPLE_CSV), "--out", str(cli_out)])
    assert rc == 0
    assert cli_out.exists()
    _ = capsys.readouterr()

    with cli_out.open("r", encoding="utf-8", newline="") as fh:
        cli_rows = list(csv.DictReader(fh))
    assert len(cli_rows) == 12

    # 5. Optional pandas DataFrame
    pd = pytest.importorskip("pandas")
    df_scored = score_dataframe(pd.read_csv(SAMPLE_CSV))
    assert len(df_scored) == 12

    max_abs_diff = 0.0
    for i, sc in enumerate(scalar_refs):
        diffs = [
            abs(float(vec["phi"][i]) - sc.phi),
            abs(float(vec["r_eceri"][i]) - sc.r_eceri),
            abs(float(csv_rows[i]["phi"]) - sc.phi),
            abs(float(csv_rows[i]["r_eceri"]) - sc.r_eceri),
            abs(float(cli_rows[i]["phi"]) - sc.phi),
            abs(float(cli_rows[i]["r_eceri"]) - sc.r_eceri),
            abs(float(df_scored.loc[i, "phi"]) - sc.phi),
            abs(float(df_scored.loc[i, "r_eceri"]) - sc.r_eceri),
        ]
        max_abs_diff = max(max_abs_diff, max(diffs))
        assert csv_rows[i]["eceri_band"] == sc.eceri_band
        assert cli_rows[i]["eceri_band"] == sc.eceri_band
        assert str(df_scored.loc[i, "eceri_band"]) == sc.eceri_band
        assert csv_rows[i]["dominant_factor"] == sc.dominant_factor
        assert csv_rows[i]["recommended_control"] == sc.recommended_control

    assert max_abs_diff < 1e-12

    # 6. Excel live-formula cached-value parity (< 1e-12)
    openpyxl = pytest.importorskip("openpyxl")
    assert EXCEL_WORKBOOK.exists(), "Expected examples/ECERI_JHA_Calculator.xlsx to exist."
    wb_val = openpyxl.load_workbook(EXCEL_WORKBOOK, data_only=True)

    # Confirm zero Excel error tokens anywhere in workbook
    for sheet_name in wb_val.sheetnames:
        ws_any = wb_val[sheet_name]
        for row in ws_any.iter_rows(values_only=True):
            for val in row:
                if isinstance(val, str):
                    for err_tok in EXCEL_ERROR_TOKENS:
                        assert err_tok not in val, f"Excel error {err_tok} found in {sheet_name}: {val}"

    ws = wb_val["JHA_Batch_Calculator"]
    excel_max_diff = 0.0
    for idx, sc in enumerate(scalar_refs):
        r = 6 + idx
        xl_f1 = float(ws.cell(r, 10).value)
        xl_f2 = float(ws.cell(r, 11).value)
        xl_f3 = float(ws.cell(r, 12).value)
        xl_f4 = float(ws.cell(r, 13).value)
        xl_phi = float(ws.cell(r, 19).value)
        xl_eceri = float(ws.cell(r, 20).value)
        xl_round = float(ws.cell(r, 21).value)
        xl_reba_band = str(ws.cell(r, 22).value)
        xl_eceri_band = str(ws.cell(r, 23).value)
        xl_up = str(ws.cell(r, 24).value) == "YES"
        xl_dom = str(ws.cell(r, 25).value)
        xl_prio = str(ws.cell(r, 26).value)
        xl_ctrl = str(ws.cell(r, 27).value)

        excel_max_diff = max(
            excel_max_diff,
            abs(xl_f1 - sc.f1),
            abs(xl_f2 - sc.f2),
            abs(xl_f3 - sc.f3),
            abs(xl_f4 - sc.f4),
            abs(xl_phi - sc.phi),
            abs(xl_eceri - sc.r_eceri),
        )
        assert xl_round == sc.r_eceri_rounded_1dp
        assert xl_reba_band == sc.reba_band
        assert xl_eceri_band == sc.eceri_band
        assert xl_up == sc.reclassified_up
        assert xl_dom == sc.dominant_factor
        assert xl_prio == sc.control_priority
        assert xl_ctrl == sc.recommended_control

    assert excel_max_diff < 1e-12

    # Check Single_Task_Card Fig. 14 anchor matches scalar_refs[0]
    ws_single = wb_val["Single_Task_Card"]
    assert abs(float(ws_single["E5"].value) - scalar_refs[0].phi) < 1e-12
    assert abs(float(ws_single["E6"].value) - scalar_refs[0].r_eceri) < 1e-12
    assert float(ws_single["E7"].value) == 8.0
    assert str(ws_single["E9"].value) == "High"
    assert "Fig. 14" in str(ws_single["F7"].value)
    # Check U.S. Imperial-to-Metric converter live outputs (32.81 ft -> 10.00 m, 4.37:12 -> 20.01 deg)
    assert abs(float(ws_single["H6"].value) - 32.81 * 0.3048) < 1e-12
    assert abs(float(ws_single["H8"].value) - np.degrees(np.arctan(4.37 / 12.0))) < 1e-9
    assert abs(float(ws_single["H10"].value) - 4.59 * 0.3048) < 1e-12
    # Check Batch OSHA trigger column evaluates cleanly across all 12 rows
    assert "1926.501(b)(11)" in str(ws.cell(6, 28).value)
    assert "1926.760(a)(1)" in str(ws.cell(9, 28).value)
    assert "None (<1.83 m)" == str(ws.cell(17, 28).value)

    # Check passwordless formula protection, conditional formatting, validations, and native chart
    wb_f = openpyxl.load_workbook(EXCEL_WORKBOOK, data_only=False)
    for sheet_name in wb_f.sheetnames:
        ws_f = wb_f[sheet_name]
        assert ws_f.protection.sheet is True, f"{sheet_name} must enable passwordless sheet protection"
        assert ws_f.protection.password is None, f"{sheet_name} sheet protection must be passwordless"

    # Cream input cells unlocked; formula cells locked
    assert wb_f["JHA_Batch_Calculator"]["D6"].protection.locked is False
    assert wb_f["JHA_Batch_Calculator"]["I32"].protection.locked is False
    assert wb_f["JHA_Batch_Calculator"]["S6"].protection.locked is True
    assert wb_f["JHA_Batch_Calculator"]["AB6"].protection.locked is True
    assert wb_f["Single_Task_Card"]["B6"].protection.locked is False
    assert wb_f["Single_Task_Card"]["H5"].protection.locked is False
    assert wb_f["Single_Task_Card"]["A32"].protection.locked is False
    assert wb_f["Single_Task_Card"]["E5"].protection.locked is True
    assert wb_f["Parameters_and_Tables"]["G18"].protection.locked is False
    assert wb_f["Parameters_and_Tables"]["G19"].protection.locked is False
    assert wb_f["Parameters_and_Tables"]["B5"].protection.locked is True

    # Conditional formatting (count total rules across containers), validations, and embedded chart present
    batch_cf_rules = sum(len(cf.rules) for cf in wb_f["JHA_Batch_Calculator"].conditional_formatting)
    single_cf_rules = sum(len(cf.rules) for cf in wb_f["Single_Task_Card"].conditional_formatting)
    assert batch_cf_rules >= 4
    assert single_cf_rules >= 4
    assert len(wb_f["JHA_Batch_Calculator"].data_validations.dataValidation) >= 7
    assert len(wb_f["Single_Task_Card"].data_validations.dataValidation) >= 6
    assert len(wb_f["Parameters_and_Tables"].data_validations.dataValidation) >= 2
    assert len(wb_f["Single_Task_Card"]._charts) == 1


def test_cli_demo_calc_and_error_handling(capsys: pytest.CaptureFixture) -> None:
    """Verify CLI demo, calc (JSON & protected), and invalid input exit code."""
    assert cli_main(["demo"]) == 0
    out_demo = capsys.readouterr().out
    assert "13.8935%" in out_demo
    assert "7.9725" in out_demo
    assert "Medium -> High" in out_demo

    assert cli_main(["calc", "--r0", "7", "--h", "10", "--s", "1", "--theta", "20", "--d", "1.4", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["r_eceri_rounded_1dp"] == 8.0
    assert payload["eceri_band"] == "High"

    assert (
        cli_main(
            ["calc", "--r0", "7", "--h", "10", "--s", "1", "--theta", "20", "--d", "1.4", "--protected", "--json"]
        )
        == 0
    )
    payload_prot = json.loads(capsys.readouterr().out)
    assert payload_prot["f4"] == 0.0
    assert payload_prot["c_edge"] == 0.0

    # Invalid R0 returns non-zero exit code 2
    rc_bad = cli_main(["calc", "--r0", "20", "--h", "5", "--s", "1", "--theta", "0", "--d", "1"])
    assert rc_bad == 2
    assert "Error:" in capsys.readouterr().err
