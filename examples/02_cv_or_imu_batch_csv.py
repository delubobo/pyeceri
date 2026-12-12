"""Batch scoring workflow for pose-estimation, wearable IMU, or JHA CSV datasets."""
from pathlib import Path

from pyeceri import score_csv, simulate_tier2_scenarios, summarize_simulation

SAMPLE_CSV = Path(__file__).resolve().parent / "sample_tasks.csv"


def main() -> None:
    scored = score_csv(SAMPLE_CSV)
    upward = [row for row in scored if row["reclassified_up"]]

    print(f"Scored {len(scored)} elevated construction tasks from {SAMPLE_CSV.name}:")
    for row in scored:
        marker = "[UP]" if row["reclassified_up"] else "    "
        print(
            f"  {marker} {row['task_id']} {row['task_name']:<30} "
            f"REBA={float(row['r0']):4.1f} -> ECERI={row['r_eceri']:6.3f} "
            f"(Phi={row['phi_pct']:5.2f}%, {row['eceri_band']:<9}, driver={row['dominant_factor']})"
        )

    print(f"\nTasks reclassified to a higher action band: {len(upward)}/{len(scored)}")

    # Seeded Tier 2 Monte Carlo sensitivity sweep (n = 5,000, Eqs. 12 to 14)
    sim = simulate_tier2_scenarios(n=5000, seed=42)
    stats = summarize_simulation(sim)
    print(
        f"Tier 2 Monte Carlo (n={stats['n_scenarios']}): "
        f"mean Phi={stats['phi_mean_pct']:.2f}% (SD={stats['phi_sd_pct']:.2f}%), "
        f"max Phi={stats['phi_max_pct']:.2f}%, "
        f"upward reclassification={stats['reclassified_up_pct']:.1f}%."
    )


if __name__ == "__main__":
    main()
