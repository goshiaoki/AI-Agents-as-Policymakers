"""
Single-agent knowledge-condition time series for Figures 6 and 8.

The four knowledge framings are:

    - base           : no knowledge prompt
    - standard       : correct epidemic dynamics (behavior-mode tailored)
    - misinformation : wrong framing (shutdowns don't matter; threat exaggerated)
    - linear         : incomplete framing (seasonal / natural progression)

For each world it draws a two-panel figure:

  Top   "Cases":                    mean over runs of daily actual_outcome
  Bottom "Transmission Multiplier": mean over runs of beta_eff / base beta

Run folders read (run = 1..max_runs), mean aggregation + recency memory:
    {mode}_{agent}_{run}                       -> base (no knowledge)
    {mode}_{agent}_knowledge_{run}             -> standard
    {mode}_{agent}_knowledge_misinfo_{run}     -> misinformation
    {mode}_{agent}_knowledge_linear_{run}      -> linear

A figure is produced when at least two conditions have data. The default
comparison window is 365 days.

Usage:
    python analysis/plot_knowledge_timeseries.py --max-days 365
    python analysis/plot_knowledge_timeseries.py --modes world1 --agents base
"""

import os
import re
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


BASE_BETA = 0.2  # matches simulation.py; bottom panel plots beta_eff / BASE_BETA

CONDITIONS = ["base", "standard", "misinformation", "linear"]

# Exact folder-name pattern per condition (mean aggregation, recency memory).
COND_PATTERN = {
    "base": lambda mode, agent: rf"^{mode}_{agent}_\d+$",
    "standard": lambda mode, agent: rf"^{mode}_{agent}_knowledge_\d+$",
    "misinformation": lambda mode, agent: rf"^{mode}_{agent}_knowledge_misinfo_\d+$",
    "linear": lambda mode, agent: rf"^{mode}_{agent}_knowledge_linear_\d+$",
}
# "base" and "standard" are the SAME conditions as Base / Knowledge in
# timeseries_world_*.png, so they reuse those exact colors (blue / dark red).
# Misinformation and Linear have no counterpart there, so they get distinct
# colors (purple / brown) that don't clash with the world_* palette.
COND_COLORS = {
    "base": "#2563eb",            # blue  (matches world_* Base)
    "standard": "#dc2626",        # dark red (matches world_* Knowledge)
    "misinformation": "#9467bd",  # purple (wrong) — no world_* counterpart
    "linear": "#8c564b",          # brown (incomplete) — no world_* counterpart
}
COND_LABELS = {
    "base": "Base",
    "standard": "Systems Knowledge",
    "misinformation": "Misinformation",
    "linear": "Linear Knowledge",
}

WORLD_TITLES = {
    "world1": "World 1 (policy feedback)",
    "world2": "World 2 (policy feedback + behavioral adaptation)",
}
WORLD_SUFFIX = {"world1": "world_1", "world2": "world_2"}
AGENT_LABELS = {"base": "Base (single agent)", "ensemble": "Ensemble"}


def load_condition_runs(results_dir: str, mode: str, agent: str,
                        condition: str) -> List[pd.DataFrame]:
    """Load every run's steps.csv for one knowledge condition (exact match)."""
    results_dir = resolve_results_dir(results_dir)
    rx = re.compile(COND_PATTERN[condition](mode, agent))
    dfs = []
    for d in sorted(os.listdir(results_dir)):
        if not rx.match(d):
            continue
        path = os.path.join(results_dir, d, "steps.csv")
        if os.path.exists(path):
            df = pd.read_csv(path)
            df["run"] = d
            dfs.append(df)
    return dfs


def day_aggregate(dfs: List[pd.DataFrame], max_days: Optional[int]) -> pd.DataFrame:
    """Average daily cases and reduction across runs, by day."""
    combined = pd.concat(dfs, ignore_index=True)
    if max_days is not None:
        combined = combined[combined["day"] <= max_days]
    combined["reduction"] = combined["beta_eff"] / BASE_BETA
    return combined.groupby("day").agg(
        actual_outcome=("actual_outcome", "mean"),
        reduction=("reduction", "mean"),
        n_runs=("run", "nunique"),
    ).reset_index()


def plot_condition(results_dir: str, mode: str, agent: str, output_dir: str,
                   max_days: Optional[int]) -> bool:
    """Draw one 2-panel figure overlaying the knowledge conditions present."""
    series = {}
    for cond in CONDITIONS:
        dfs = load_condition_runs(results_dir, mode, agent, cond)
        if dfs:
            series[cond] = (day_aggregate(dfs, max_days), len(dfs))

    if len(series) < 2:
        return False

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), height_ratios=[2, 1])

    overall_max_day = 1
    for cond in CONDITIONS:
        if cond not in series:
            continue
        grouped, n = series[cond]
        overall_max_day = max(overall_max_day, int(grouped["day"].max()))
        label = COND_LABELS[cond]
        ax1.plot(grouped["day"], grouped["actual_outcome"],
                 color=COND_COLORS[cond], linewidth=2, label=label, alpha=0.85)
        ax2.plot(grouped["day"], grouped["reduction"],
                 color=COND_COLORS[cond], linewidth=2, label=label, alpha=0.85)

    x_max = max_days if max_days is not None else overall_max_day

    cond_label = AGENT_LABELS.get(agent, agent)
    title = f"{WORLD_TITLES[mode]} — {cond_label}: knowledge-condition comparison"

    ax1.set_ylabel("Cases", fontsize=22)
    ax1.set_title(title, fontsize=21, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=14)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(1, x_max)
    ax1.tick_params(axis="y", labelsize=18)
    ax1.tick_params(axis="x", labelbottom=False)

    ax2.set_xlabel("Day", fontsize=22)
    ax2.set_ylabel("Transmission Multiplier", fontsize=22)
    ax2.set_ylim(0, 1.1)
    ax2.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax2.set_yticklabels(["0", "0.25", "0.5", "0.75", "1.0"], fontsize=18)
    ax2.legend(loc="lower left", fontsize=14)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(1, x_max)
    ax2.tick_params(axis="x", labelsize=18)

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(
        output_dir, f"timeseries_knowledge_{WORLD_SUFFIX[mode]}_{agent}.png"
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()

    csv_rows = []
    for cond in CONDITIONS:
        if cond not in series:
            continue
        g = series[cond][0].copy()
        g.insert(0, "knowledge_condition", cond)
        csv_rows.append(g)
    pd.concat(csv_rows, ignore_index=True).to_csv(out_path.replace(".png", ".csv"), index=False)

    present = ", ".join(c for c in CONDITIONS if c in series)
    print(f"Saved: {out_path}  (conditions: {present})")
    return True


def main():
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser(
        description="Overlay base/standard/misinformation/linear knowledge conditions."
    )
    parser.add_argument("--results-dir", type=str,
                        default=os.path.join(repo_root, "results"),
                        help="Directory with run folders (default: <repo>/results)")
    parser.add_argument("--output-dir", type=str,
                        default=os.path.join(repo_root, "analysis", "output"),
                        help="Where to write PNGs (default: <repo>/analysis/output)")
    parser.add_argument("--modes", nargs="+", choices=tuple(WORLD_TITLES),
                        default=["world1", "world2"])
    parser.add_argument("--agents", nargs="+", choices=("base",), default=["base"])
    parser.add_argument("--max-days", type=int, default=365,
                        help="Clip x-axis and averaging to this day (default: 365)")
    args = parser.parse_args()

    n = 0
    for mode in args.modes:
        for agent in args.agents:
            if plot_condition(args.results_dir, mode, agent,
                              args.output_dir, args.max_days):
                n += 1
    if n == 0:
        print("No condition had >=2 knowledge conditions with data; nothing plotted.")
    else:
        print(f"\nGenerated {n} knowledge-condition figure(s) in {args.output_dir}")


if __name__ == "__main__":
    main()
