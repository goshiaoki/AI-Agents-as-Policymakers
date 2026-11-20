"""
World 1 aggregation-comparison time series for Figure A4.

Companion to analysis/timeseries_world_*.png, but instead of comparing the four
experimental conditions it overlays the THREE ensemble aggregation methods
(mean / median / trimmed-mean) so you can see whether the way the 10 LLM members
are combined changes the dynamics.

For each World 1 ensemble condition it draws a two-panel figure:

  Top   "Cases":                    mean over runs of daily actual_outcome
  Bottom "Transmission Multiplier": mean over runs of beta_eff / base beta

with one colored line per aggregation method.

Run folders read (run = 1..max_runs):
    {mode}_ensemble[_knowledge]_{run}          -> mean   (no suffix)
    {mode}_ensemble[_knowledge]_median_{run}   -> median
    {mode}_ensemble[_knowledge]_trimmed_{run}  -> trimmed

The default comparison window is 365 days. Each day's mean uses the runs
that reached that day.

Usage:
    python analysis/plot_aggregation_timeseries.py
    python analysis/plot_aggregation_timeseries.py --results-dir results/seed_42
"""

import os
import argparse
from typing import List, Optional

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

if __package__:
    from .result_paths import resolve_results_dir
else:
    from result_paths import resolve_results_dir


# Base transmission rate (R0 = beta * infectious_period); matches simulation.py
# and generate_all_plots.py. The bottom panel plots beta_eff / BASE_BETA, i.e.
# the remaining transmission fraction (1.0 = no reduction, lower = more reduction).
BASE_BETA = 0.2

# The three ensemble aggregations being compared (the suffix used in folder names;
# "mean" has no suffix because it predates the others).
AGGREGATIONS = ["mean", "median", "trimmed"]
AGG_SUFFIX = {"mean": "", "median": "_median", "trimmed": "_trimmed"}
AGG_COLORS = {"mean": "#1f77b4", "median": "#ff7f0e", "trimmed": "#2ca02c"}
AGG_LABELS = {"mean": "Mean", "median": "Median", "trimmed": "Trimmed mean (8)"}

WORLD_TITLES = {
    "world1": "World 1 (policy feedback)",
    "world2": "World 2 (policy feedback + behavioral adaptation)",
}
WORLD_SUFFIX = {"world1": "world_1", "world2": "world_2"}


def load_agg_runs(results_dir: str, mode: str, knowledge: bool,
                  aggregation: str, max_runs: int = 10) -> List[pd.DataFrame]:
    """Load every run's steps.csv for one (mode, knowledge, aggregation)."""
    results_dir = resolve_results_dir(results_dir)
    suffix = "_knowledge" if knowledge else ""
    agg_suffix = AGG_SUFFIX[aggregation]
    dfs = []
    for i in range(1, max_runs + 1):
        path = os.path.join(
            results_dir, f"{mode}_ensemble{suffix}{agg_suffix}_{i}", "steps.csv"
        )
        if os.path.exists(path):
            df = pd.read_csv(path)
            df["run"] = i
            dfs.append(df)
    return dfs


def day_aggregate(dfs: List[pd.DataFrame], max_days: Optional[int]) -> pd.DataFrame:
    """Average daily cases and reduction across runs, by day."""
    combined = pd.concat(dfs, ignore_index=True)
    if max_days is not None:
        combined = combined[combined["day"] <= max_days]
    combined["reduction"] = combined["beta_eff"] / BASE_BETA
    grouped = combined.groupby("day").agg(
        actual_outcome=("actual_outcome", "mean"),
        reduction=("reduction", "mean"),
        n_runs=("run", "nunique"),
    ).reset_index()
    return grouped


def plot_world_condition(results_dir: str, mode: str, knowledge: bool,
                         output_dir: str, max_days: Optional[int],
                         max_runs: int = 10) -> bool:
    """Draw one 2-panel figure overlaying the 3 aggregations."""
    series = {}
    for agg in AGGREGATIONS:
        dfs = load_agg_runs(results_dir, mode, knowledge, agg, max_runs)
        if dfs:
            series[agg] = (day_aggregate(dfs, max_days), len(dfs))

    if not series:
        return False

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), height_ratios=[2, 1])

    overall_max_day = 1
    for agg in AGGREGATIONS:
        if agg not in series:
            continue
        grouped, n = series[agg]
        overall_max_day = max(overall_max_day, int(grouped["day"].max()))
        label = AGG_LABELS[agg]
        ax1.plot(grouped["day"], grouped["actual_outcome"],
                 color=AGG_COLORS[agg], linewidth=2, linestyle=":", label=label, alpha=0.85)
        ax2.plot(grouped["day"], grouped["reduction"],
                 color=AGG_COLORS[agg], linewidth=2, linestyle=":", label=label, alpha=0.85)

    x_max = max_days if max_days is not None else overall_max_day

    cond_label = "Ensemble with Knowledge" if knowledge else "Ensemble"
    title = f"{WORLD_TITLES[mode]} — {cond_label}: aggregation comparison"

    # Top panel
    ax1.set_ylabel("Cases", fontsize=22)
    ax1.set_title(title, fontsize=22, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=15)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(1, x_max)
    ax1.tick_params(axis="y", labelsize=18)
    ax1.tick_params(axis="x", labelbottom=False)

    # Bottom panel
    ax2.set_xlabel("Day", fontsize=22)
    ax2.set_ylabel("Transmission Multiplier", fontsize=22)
    ax2.set_ylim(0, 1.1)
    ax2.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax2.set_yticklabels(["0", "0.25", "0.5", "0.75", "1.0"], fontsize=18)
    ax2.legend(loc="lower left", fontsize=15)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(1, x_max)
    ax2.tick_params(axis="x", labelsize=18)

    os.makedirs(output_dir, exist_ok=True)
    cond_suffix = "ensemble_knowledge" if knowledge else "ensemble"
    out_path = os.path.join(
        output_dir, f"timeseries_agg_{WORLD_SUFFIX[mode]}_{cond_suffix}.png"
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()

    csv_rows = []
    for agg in AGGREGATIONS:
        if agg not in series:
            continue
        g = series[agg][0].copy()
        g.insert(0, "aggregation", agg)
        csv_rows.append(g)
    pd.concat(csv_rows, ignore_index=True).to_csv(out_path.replace(".png", ".csv"), index=False)

    present = ", ".join(a for a in AGGREGATIONS if a in series)
    print(f"Saved: {out_path}  (aggregations: {present})")
    return True


def main():
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    default_results = os.path.join(repo_root, "results")
    default_output = os.path.join(repo_root, "analysis", "output")

    parser = argparse.ArgumentParser(
        description="Generate the World 1 aggregation time series in Figure A4."
    )
    parser.add_argument("--results-dir", type=str, default=default_results,
                        help="Directory with run folders (default: <repo>/results)")
    parser.add_argument("--output-dir", type=str, default=default_output,
                        help="Where to write PNGs (default: <repo>/analysis/output)")
    parser.add_argument("--modes", nargs="+", choices=("world1",), default=["world1"])
    parser.add_argument("--max-days", type=int, default=365,
                        help="Clip x-axis and averaging to this day (default: 365)")
    parser.add_argument("--max-runs", type=int, default=10,
                        help="Max run index to look for per condition (default: 10)")
    args = parser.parse_args()

    n = 0
    for mode in args.modes:
        for knowledge in (False, True):
            if plot_world_condition(args.results_dir, mode, knowledge,
                                    args.output_dir, args.max_days, args.max_runs):
                n += 1
    print(f"\nGenerated {n} aggregation-comparison figure(s) in {args.output_dir}")


if __name__ == "__main__":
    main()
