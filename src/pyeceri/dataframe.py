"""Batch tabular and CSV scoring helpers for ECERI workflows.

Supports both pandas DataFrames (optional extra) and zero-dependency standard
library CSV files so researchers can score computer-vision, IMU, or JHA logs
directly from disk or memory.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np

from pyeceri.core import ClassifyMode, compute_eceri_batch
from pyeceri.tables import get_control_recommendation


def _parse_bool_cell(raw: Any, default: bool = True) -> bool:
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    text = str(raw).strip().lower()
    if text == "":
        return default
    if text in ("1", "true", "t", "yes", "y", "unprotected"):
        return True
    if text in ("0", "false", "f", "no", "n", "protected"):
        return False
    raise ValueError(f"Cannot parse boolean value from {raw!r}.")


def score_dataframe(
    df: Any,
    *,
    r0_col: str = "r0",
    h_col: str = "h_m",
    s_col: str = "s",
    theta_col: str = "theta_deg",
    d_col: str = "d_m",
    unprotected_col: str | None = "unprotected_edge",
    height_gate_m: float = 0.0,
    classify_on: ClassifyMode = "rounded_int",
) -> Any:
    """Append exact ECERI scores, factor attribution, and Table 9 controls to a DataFrame.

    Parameters
    ----------
    df:
        A ``pandas.DataFrame`` containing columns for baseline REBA and the four
        contextual factors.
    r0_col, h_col, s_col, theta_col, d_col:
        Column names for baseline REBA, working height (m), surface condition
        (0 to 3), slope angle (deg), and unprotected edge distance (m).
    unprotected_col:
        Optional boolean column name indicating whether an unprotected edge is
        present. When omitted or not found in ``df``, all rows default to True.
    height_gate_m:
        Optional height activation gate in meters (default ``0.0``).
    classify_on:
        ``"rounded_int"`` (default), ``"rounded_1dp"``, or ``"raw"``.
    """
    try:
        import pandas as pd
    except ImportError as exc:
        raise ImportError(
            "pandas is required for score_dataframe(); install with `pip install pyeceri[pandas]` "
            "or use `score_csv()` for stdlib CSV scoring."
        ) from exc

    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas.DataFrame, got {type(df).__name__}.")

    required = [r0_col, h_col, s_col, theta_col, d_col]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required column(s): {missing}.")

    if unprotected_col is not None and unprotected_col in df.columns:
        unprot_mask = np.array(
            [_parse_bool_cell(v, default=True) for v in df[unprotected_col].tolist()],
            dtype=bool,
        )
    else:
        unprot_mask = np.ones(len(df), dtype=bool)

    out = df.copy()
    if len(out) == 0:
        for col in (
            "f1",
            "f2",
            "f3",
            "f4",
            "c_height",
            "c_surface",
            "c_slope",
            "c_edge",
            "c_inter_hs",
            "c_inter_hth",
            "c_inter_sd",
            "c_interactions",
            "phi",
            "phi_pct",
            "r_eceri",
            "r_eceri_rounded_1dp",
            "reba_level",
            "eceri_level",
            "reba_band",
            "eceri_band",
            "reclassified_up",
            "dominant_factor",
            "dominant_factor_display",
            "control_priority",
            "control_emphasis",
            "recommended_control",
        ):
            out[col] = []
        return out

    res = compute_eceri_batch(
        r0=out[r0_col].to_numpy(dtype=float),
        h_m=out[h_col].to_numpy(dtype=float),
        s=out[s_col].to_numpy(dtype=float),
        theta_deg=out[theta_col].to_numpy(dtype=float),
        d_m=out[d_col].to_numpy(dtype=float),
        unprotected_mask=unprot_mask,
        height_gate_m=height_gate_m,
        classify_on=classify_on,
    )

    for key, values in res.items():
        out[key] = values

    priorities: list[str] = []
    emphases: list[str] = []
    controls: list[str] = []
    for band, dom, disp in zip(
        res["eceri_band"].tolist(),
        res["dominant_factor"].tolist(),
        res["dominant_factor_display"].tolist(),
    ):
        rec = get_control_recommendation(str(band), str(dom))
        ctrl = rec["recommended_control"]
        if " (Tie)" in str(disp):
            others = ", ".join(str(disp).replace(" (Tie)", "").split(" / ")[1:])
            ctrl = f"{ctrl} [Tied driver: also review {others} controls]"
        priorities.append(rec["priority"])
        emphases.append(rec["emphasis"])
        controls.append(ctrl)

    out["control_priority"] = priorities
    out["control_emphasis"] = emphases
    out["recommended_control"] = controls
    return out


def score_csv(
    input_path: str | Path,
    output_path: str | Path | None = None,
    *,
    r0_col: str = "r0",
    h_col: str = "h_m",
    s_col: str = "s",
    theta_col: str = "theta_deg",
    d_col: str = "d_m",
    unprotected_col: str | None = "unprotected_edge",
    height_gate_m: float = 0.0,
    classify_on: ClassifyMode = "rounded_int",
) -> list[dict[str, Any]]:
    """Score a CSV file using pure stdlib CSV + NumPy without requiring pandas."""
    in_path = Path(input_path)
    with in_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError(f"CSV file {in_path} has no header row.")
        fieldnames = list(reader.fieldnames)
        rows = list(reader)

    required = [r0_col, h_col, s_col, theta_col, d_col]
    missing = [c for c in required if c not in fieldnames]
    if missing:
        raise KeyError(f"CSV file {in_path} is missing required column(s): {missing}.")

    has_unprot = unprotected_col is not None and unprotected_col in fieldnames
    added_fields = [
        "f1",
        "f2",
        "f3",
        "f4",
        "c_height",
        "c_surface",
        "c_slope",
        "c_edge",
        "c_inter_hs",
        "c_inter_hth",
        "c_inter_sd",
        "c_interactions",
        "phi",
        "phi_pct",
        "r_eceri",
        "r_eceri_rounded_1dp",
        "reba_level",
        "eceri_level",
        "reba_band",
        "eceri_band",
        "reclassified_up",
        "dominant_factor",
        "dominant_factor_display",
        "control_priority",
        "control_emphasis",
        "recommended_control",
    ]

    scored_rows: list[dict[str, Any]] = []
    if rows:
        r0_arr = np.array([float(r[r0_col]) for r in rows], dtype=float)
        h_arr = np.array([float(r[h_col]) for r in rows], dtype=float)
        s_arr = np.array([float(r[s_col]) for r in rows], dtype=float)
        th_arr = np.array([float(r[theta_col]) for r in rows], dtype=float)
        d_arr = np.array([float(r[d_col]) for r in rows], dtype=float)
        unprot_arr = (
            np.array([_parse_bool_cell(r[unprotected_col], default=True) for r in rows], dtype=bool)
            if has_unprot and unprotected_col is not None
            else np.ones(len(rows), dtype=bool)
        )

        res = compute_eceri_batch(
            r0=r0_arr,
            h_m=h_arr,
            s=s_arr,
            theta_deg=th_arr,
            d_m=d_arr,
            unprotected_mask=unprot_arr,
            height_gate_m=height_gate_m,
            classify_on=classify_on,
        )

        for idx, base_row in enumerate(rows):
            row_out: dict[str, Any] = dict(base_row)
            band = str(res["eceri_band"][idx])
            dom = str(res["dominant_factor"][idx])
            disp = str(res["dominant_factor_display"][idx])
            rec = get_control_recommendation(band, dom)
            ctrl = rec["recommended_control"]
            if " (Tie)" in disp:
                others = ", ".join(disp.replace(" (Tie)", "").split(" / ")[1:])
                ctrl = f"{ctrl} [Tied driver: also review {others} controls]"

            row_out.update(
                {
                    "f1": float(res["f1"][idx]),
                    "f2": float(res["f2"][idx]),
                    "f3": float(res["f3"][idx]),
                    "f4": float(res["f4"][idx]),
                    "c_height": float(res["c_height"][idx]),
                    "c_surface": float(res["c_surface"][idx]),
                    "c_slope": float(res["c_slope"][idx]),
                    "c_edge": float(res["c_edge"][idx]),
                    "c_inter_hs": float(res["c_inter_hs"][idx]),
                    "c_inter_hth": float(res["c_inter_hth"][idx]),
                    "c_inter_sd": float(res["c_inter_sd"][idx]),
                    "c_interactions": float(res["c_interactions"][idx]),
                    "phi": float(res["phi"][idx]),
                    "phi_pct": float(res["phi_pct"][idx]),
                    "r_eceri": float(res["r_eceri"][idx]),
                    "r_eceri_rounded_1dp": float(res["r_eceri_rounded_1dp"][idx]),
                    "reba_level": int(res["reba_level"][idx]),
                    "eceri_level": int(res["eceri_level"][idx]),
                    "reba_band": str(res["reba_band"][idx]),
                    "eceri_band": band,
                    "reclassified_up": bool(res["reclassified_up"][idx]),
                    "dominant_factor": dom,
                    "dominant_factor_display": disp,
                    "control_priority": rec["priority"],
                    "control_emphasis": rec["emphasis"],
                    "recommended_control": ctrl,
                }
            )
            scored_rows.append(row_out)

    if output_path is not None:
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_fields = fieldnames + [f for f in added_fields if f not in fieldnames]
        with out_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=out_fields)
            writer.writeheader()
            for row in scored_rows:
                writer.writerow(row)

    return scored_rows
