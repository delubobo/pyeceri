"""Command-line interface for pyeceri.

Subcommands:
  - ``pyeceri demo``: Reproduce the published JSR 2026 Fig. 14 worked example.
  - ``pyeceri calc``: Evaluate a single elevated construction task state.
  - ``pyeceri score``: Batch-score a CSV file and print a tabular summary.
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from pyeceri import __version__
from pyeceri.core import ECERIResult, compute_eceri
from pyeceri.dataframe import score_csv
from pyeceri.tables import describe_surface_condition


def _format_scalar_report(res: ECERIResult, title: str = "ECERI Task Evaluation") -> str:
    surf = describe_surface_condition(res.s)
    lines = [
        f"{title} (pyeceri v{__version__})",
        "=" * 72,
        f"Inputs : R0={res.r0:g} ({res.reba_band}), h={res.h_m:g} m, "
        f"s={res.s:g} ({surf.label}), theta={res.theta_deg:g} deg, "
        f"d={res.d_m:g} m, unprotected_edge={res.unprotected_edge}",
        f"Config : height_gate_m={res.height_gate_m:g} m, classify_on={res.classify_on}",
        "-" * 72,
        f"Phi(x) : {res.phi:.6f} ({res.phi_pct:.4f}% | {res.phi_pct:.1f}%)",
        f"ECERI  : {res.r_eceri:.4f} (1-dp rounded: {res.r_eceri_rounded_1dp:.1f})",
        f"Band   : {res.reba_band} -> {res.eceri_band} "
        f"(reclassified_up={'YES' if res.reclassified_up else 'NO'})",
        "-" * 72,
        "Additive Factor Decomposition (percentage points of Phi):",
        f"  Height (HF)         : {res.c_height * 100.0:6.3f}%  ({res.c_height * 100.0:.1f} pp)",
        f"  Slope (SLF)         : {res.c_slope * 100.0:6.3f}%  ({res.c_slope * 100.0:.1f} pp)",
        f"  Edge (EPF)          : {res.c_edge * 100.0:6.3f}%  ({res.c_edge * 100.0:.1f} pp)",
        f"  Surface (SF)        : {res.c_surface * 100.0:6.3f}%  ({res.c_surface * 100.0:.1f} pp)",
        f"  Interactions (3)    : {res.c_interactions * 100.0:6.3f}%  ({res.c_interactions * 100.0:.1f} pp) "
        f"[HS={res.c_inter_hs * 100.0:.3f}%, HSlope={res.c_inter_hth * 100.0:.3f}%, SE={res.c_inter_sd * 100.0:.3f}%]",
        f"  Total Amplification : {res.phi_pct:6.4f}%  ({res.phi_pct:.1f}%)",
        "-" * 72,
        f"Dominant Driver : {res.dominant_factor_display}",
        f"Action Priority : {res.control_priority} ({res.control_emphasis})",
        f"Table 9 Control : {res.recommended_control}",
        "=" * 72,
    ]
    return "\n".join(lines)


def _cmd_demo(args: argparse.Namespace) -> int:
    res = compute_eceri(
        r0=7.0,
        h_m=10.0,
        s=1.0,
        theta_deg=20.0,
        d_m=1.4,
        classify_on="rounded_int",
    )
    res_1dp = compute_eceri(
        r0=7.0,
        h_m=10.0,
        s=1.0,
        theta_deg=20.0,
        d_m=1.4,
        classify_on="rounded_1dp",
    )
    res_raw = compute_eceri(
        r0=7.0,
        h_m=10.0,
        s=1.0,
        theta_deg=20.0,
        d_m=1.4,
        classify_on="raw",
    )
    if args.json:
        print(json.dumps(res.to_dict(), indent=2))
        return 0

    print(_format_scalar_report(res, title="JSR 2026 Fig. 14 Worked Example Benchmark"))
    print(
        f"Note on classify_on: rounded_int -> 8 ({res.eceri_band}, default matching Table 5 & Fig. 14) | "
        f"rounded_1dp -> {res_1dp.r_eceri_rounded_1dp:.1f} ({res_1dp.eceri_band}) | "
        f"raw -> {res_raw.r_eceri:.4f} ({res_raw.eceri_band})."
    )
    return 0


def _cmd_calc(args: argparse.Namespace) -> int:
    res = compute_eceri(
        r0=args.r0,
        h_m=args.h,
        s=args.s,
        theta_deg=args.theta,
        d_m=args.d,
        unprotected_edge=not args.protected,
        height_gate_m=args.height_gate,
        classify_on=args.classify_on,
    )
    if args.json:
        print(json.dumps(res.to_dict(), indent=2))
    else:
        print(_format_scalar_report(res))
    return 0


def _cmd_score(args: argparse.Namespace) -> int:
    rows = score_csv(
        input_path=args.input_csv,
        output_path=args.out,
        height_gate_m=args.height_gate,
        classify_on=args.classify_on,
    )
    if args.json:
        print(json.dumps(rows, indent=2))
        return 0

    header = (
        f"{'Task':<28} {'R0':>4} {'h(m)':>5} {'s':>3} {'th':>5} {'d(m)':>5} "
        f"{'Phi%':>6} {'ECERI':>6} {'Band':<10} {'Up':>3} {'Driver':<20} Control"
    )
    print(header)
    print("-" * len(header) + "-" * 28)
    for idx, row in enumerate(rows, start=1):
        tid = str(row.get("task_id") or row.get("task_name") or f"Row{idx:02d}")
        if "task_name" in row and "task_id" in row:
            label = f"{row['task_id']}:{row['task_name']}"
        else:
            label = tid
        label = (label[:26] + "..") if len(label) > 28 else label
        up_flag = "YES" if row["reclassified_up"] else "no"
        print(
            f"{label:<28} "
            f"{float(row['r0']):4.1f} "
            f"{float(row['h_m']):5.1f} "
            f"{float(row['s']):3.0f} "
            f"{float(row['theta_deg']):5.1f} "
            f"{float(row['d_m']):5.2f} "
            f"{float(row['phi_pct']):6.2f} "
            f"{float(row['r_eceri']):6.3f} "
            f"{str(row['eceri_band']):<10} "
            f"{up_flag:>3} "
            f"{str(row['dominant_factor_display']):<20} "
            f"{row['recommended_control']}"
        )
    up_count = sum(1 for r in rows if r["reclassified_up"])
    print(f"\nScored {len(rows)} rows ({up_count} reclassified upward).")
    if args.out:
        print(f"Wrote scored CSV to: {args.out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pyeceri",
        description="Elevated Construction Ergonomic Risk Index (ECERI) CLI (Lan & Awolusi, 2026).",
    )
    parser.add_argument("--version", action="version", version=f"pyeceri {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Reproduce the published JSR 2026 Fig. 14 worked example.")
    p_demo.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_demo.set_defaults(func=_cmd_demo)

    p_calc = sub.add_parser("calc", help="Evaluate a single elevated construction task.")
    p_calc.add_argument("--r0", type=float, required=True, help="Baseline postural REBA score [1, 15].")
    p_calc.add_argument("--h", type=float, required=True, help="Working height in meters.")
    p_calc.add_argument("--s", type=float, required=True, help="Surface condition [0, 3].")
    p_calc.add_argument("--theta", type=float, required=True, help="Surface slope angle in degrees.")
    p_calc.add_argument("--d", type=float, required=True, help="Unprotected edge distance in meters.")
    p_calc.add_argument(
        "--protected",
        action="store_true",
        help="Mark fall edge as protected by compliant guardrails or covers (sets f4 = 0).",
    )
    p_calc.add_argument(
        "--height-gate",
        type=float,
        default=0.0,
        help="Optional height gate in meters (e.g., 1.8288 for OSHA 6 ft).",
    )
    p_calc.add_argument(
        "--classify-on",
        choices=("rounded_int", "rounded_1dp", "raw"),
        default="rounded_int",
        help="Action-band classification rule (default: rounded_int).",
    )
    p_calc.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_calc.set_defaults(func=_cmd_calc)

    p_score = sub.add_parser("score", help="Batch-score elevated work rows in a CSV file.")
    p_score.add_argument("input_csv", help="Path to input CSV with r0, h_m, s, theta_deg, d_m columns.")
    p_score.add_argument("--out", default=None, help="Optional output CSV path.")
    p_score.add_argument(
        "--height-gate",
        type=float,
        default=0.0,
        help="Optional height gate in meters (default: 0.0).",
    )
    p_score.add_argument(
        "--classify-on",
        choices=("rounded_int", "rounded_1dp", "raw"),
        default="rounded_int",
        help="Action-band classification rule (default: rounded_int).",
    )
    p_score.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_score.set_defaults(func=_cmd_score)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (ValueError, KeyError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
