"""Generate Appendix Figure A1 for World 1.

Overlay daily-noise benchmark controls with the mean LLM trajectories for
the Base and Systems Knowledge conditions.

    python analysis/benchmark_vs_llm.py
"""

import os
import re
import sys
import argparse

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

if __package__:
    from .result_paths import resolve_results_dir
else:
    from result_paths import resolve_results_dir

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from simulation import SEIRModel, NOISE_RANGE  # noqa: E402
from benchmark_controls import STRATEGIES, simulate  # noqa: E402

BASE_BETA = 0.2

# LLM conditions to overlay (folder regex, label, colour).
LLM_CONDS = [
    (r"^world1_base_\d+$", "LLM (Base)", "#2563eb"),
    (r"^world1_base_knowledge_\d+$", "LLM (Systems Knowledge)", "#dc2626"),
]


def load_llm(results_dir, pattern, max_days):
    results_dir = resolve_results_dir(results_dir)
    rx = re.compile(pattern)
    runs = []
    for d in sorted(os.listdir(results_dir)):
        if not rx.match(d):
            continue
        p = os.path.join(results_dir, d, "steps.csv")
        if os.path.exists(p):
            df = pd.read_csv(p)
            df = df[df["day"] <= max_days]
            df["reduction"] = df["beta_eff"] / BASE_BETA
            runs.append(df)
    return runs


def daily_mean(runs):
    c = pd.concat([r[["day", "actual_outcome", "reduction"]] for r in runs], ignore_index=True)
    return c.groupby("day").agg(cases=("actual_outcome", "mean"),
                                g=("reduction", "mean")).reset_index()


def main():
    repo = os.path.dirname(HERE)
    p = argparse.ArgumentParser(description="Benchmark vs LLM comparison.")
    p.add_argument("--results-dir", default=os.path.join(repo, "results"))
    p.add_argument("--output-dir", default=os.path.join(repo, "analysis", "output"))
    p.add_argument("--days", type=int, default=365)
    args = p.parse_args()
    days = args.days

    m = SEIRModel()
    beta, lat, inf, N, I0, E0 = m.beta, m.latent_period, m.infectious_period, m.N, m.I0, m.E0

    # LLM conditions
    llm = {}
    for pattern, label, color in LLM_CONDS:
        runs = load_llm(args.results_dir, pattern, days)
        if runs:
            llm[label] = {"color": color, "daily": daily_mean(runs)}

    # Benchmark controls share one daily noise sequence (seed 42).
    overlay_noises = np.random.default_rng(42).uniform(*NOISE_RANGE, size=days)
    bench_overlay = {key: simulate(g_fn, beta, lat, inf, N, I0, E0, days, noises=overlay_noises)
                     for key, _, _, g_fn in STRATEGIES}
    os.makedirs(args.output_dir, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), height_ratios=[2, 1], sharex=True)
    for key, label, color, _ in STRATEGIES:
        df = bench_overlay[key]
        ax1.plot(df["day"], df["cases"], color=color, lw=2.2, label=label, alpha=0.9)
        ax2.plot(df["day"], df["g"], color=color, lw=2.2, label=label, alpha=0.9)
    for label, d in llm.items():
        ax1.plot(d["daily"]["day"], d["daily"]["cases"], color=d["color"], lw=3.0, label=label)
        ax2.plot(d["daily"]["day"], d["daily"]["g"], color=d["color"], lw=3.0, label=label)
    ax1.set_ylabel("Cases", fontsize=18)
    ax1.set_title("Benchmark controls (non-LLM) vs LLM agent — World 1",
                  fontsize=18, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=12)
    ax1.grid(True, alpha=0.3); ax1.tick_params(axis="y", labelsize=14)
    ax2.set_xlabel("Day", fontsize=18)
    ax2.set_ylabel("Transmission Multiplier", fontsize=16)
    ax2.set_ylim(0, 1.1); ax2.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax2.grid(True, alpha=0.3); ax2.set_xlim(1, days); ax2.tick_params(axis="both", labelsize=14)
    output_path = os.path.join(args.output_dir, "benchmark_controls_noisy_with_llm.png")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
