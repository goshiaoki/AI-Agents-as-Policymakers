"""Separate Base and Ensemble variability panels for Figures A7 and A8.

Panels in each world share a cases y-axis. Thin lines show individual runs,
the bold line shows the mean, and the band shows +/- 1 SD.

Usage:
    python analysis/plot_run_variance_matched.py
    python analysis/plot_run_variance_matched.py --mode world1
"""

import os
import re
import argparse

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

if __package__:
    from .result_paths import resolve_results_dir
else:
    from result_paths import resolve_results_dir

BASE_BETA = 0.2
WORLD_TITLES = {
    "world1": "World 1 (policy feedback)",
    "world2": "World 2 (policy feedback + behavioral adaptation)",
}
# (condition folder, agent label, colour from timeseries_world_*.png)
CONDS = [
    ("base", "Base (single agent)", "#2563eb"),
    ("ensemble", "Ensemble", "#FF8800"),
]


def load_runs(results_dir, mode, cond, max_days):
    results_dir = resolve_results_dir(results_dir)
    rx = re.compile(rf"^{mode}_{cond}_\d+$")
    runs = []
    for d in sorted(os.listdir(results_dir)):
        if not rx.match(d):
            continue
        p = os.path.join(results_dir, d, "steps.csv")
        if os.path.exists(p):
            df = pd.read_csv(p)
            if max_days is not None:
                df = df[df["day"] <= max_days]
            df["reduction"] = df["beta_eff"] / BASE_BETA
            runs.append(df)
    return runs


def band(ax, runs, col, color):
    """Draw thin per-run lines, the mean, and a ±1 SD band."""
    for df in runs:
        ax.plot(df["day"], df[col], color=color, lw=0.7, alpha=0.28)
    combined = pd.concat([df[["day", col]] for df in runs], ignore_index=True)
    g = combined.groupby("day")[col].agg(["mean", "std"]).reset_index()
    ax.fill_between(g["day"], g["mean"] - g["std"], g["mean"] + g["std"],
                    color=color, alpha=0.18)
    ax.plot(g["day"], g["mean"], color=color, lw=2.4)


def style_axes(ax1, ax2, title, xmax, cases_ymax):
    ax1.set_ylabel("Cases", fontsize=20)
    ax1.set_title(title, fontsize=17, fontweight="bold")
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(1, xmax)
    ax1.set_ylim(0, cases_ymax)
    ax1.tick_params(axis="y", labelsize=15)
    ax1.tick_params(axis="x", labelbottom=False)
    ax2.set_xlabel("Day", fontsize=18)
    ax2.set_ylabel("Transmission Multiplier", fontsize=16)
    ax2.set_ylim(0, 1.1)
    ax2.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(1, xmax)
    ax2.tick_params(axis="both", labelsize=15)


def plot_world(results_dir, output_dir, mode, max_days):
    xmax = max_days if max_days else 365
    world_title = WORLD_TITLES[mode]

    data = {c: load_runs(results_dir, mode, c, max_days) for c, _, _ in CONDS}
    # common Cases y-limit across both conditions (aligned axis)
    cases_ymax = 0.0
    for c, _, _ in CONDS:
        for df in data[c]:
            cases_ymax = max(cases_ymax, float(df["actual_outcome"].max()))
    cases_ymax *= 1.05
    os.makedirs(output_dir, exist_ok=True)

    # --- individual figures (aligned Cases y, matched colour, clean title) ---
    for cond, label, color in CONDS:
        runs = data[cond]
        if not runs:
            continue
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), height_ratios=[2, 1])
        band(ax1, runs, "actual_outcome", color)
        band(ax2, runs, "reduction", color)
        style_axes(ax1, ax2, f"{world_title} — {label}: run-to-run variability (thin = each run)",
                   xmax, cases_ymax=cases_ymax)
        suffix = mode.replace("world", "world_")
        out = os.path.join(output_dir, f"run_variance_{suffix}_{cond}_matched.png")
        fig.tight_layout()
        fig.savefig(out, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {out}")


def main():
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    p = argparse.ArgumentParser(description="Generate the Base and Ensemble panels of Figures A7 and A8.")
    p.add_argument("--results-dir", default=os.path.join(repo, "results"))
    p.add_argument("--output-dir", default=os.path.join(repo, "analysis", "output"))
    p.add_argument("--mode", choices=tuple(WORLD_TITLES),
                   help="Generate panels for one world (default: both)")
    p.add_argument("--max-days", type=int, default=365)
    args = p.parse_args()
    max_days = None if args.max_days == 0 else args.max_days
    modes = [args.mode] if args.mode else WORLD_TITLES
    for mode in modes:
        plot_world(args.results_dir, args.output_dir, mode, max_days)


if __name__ == "__main__":
    main()
