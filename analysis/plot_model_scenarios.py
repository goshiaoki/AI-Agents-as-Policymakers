"""
Figure A3 panels for the three paper models and four knowledge scenarios.

For each requested model it draws a 2-panel figure (Cases / Reduction in
transmission) with the four scenarios overlaid (colour = scenario):

    base, knowledge (standard/correct), misinformation, linear

Each scenario uses 10 runs with the original prompt variant.

So with three models you get three figures, each comparing that model's
behaviour across the four scenarios.

Usage:
    python analysis/plot_model_scenarios.py
    python analysis/plot_model_scenarios.py --models gpt-5-nano claude-opus-4-8 gemini-3.5-flash \
        --max-days 365
"""

import os
import sys
import argparse

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_model_timeseries import collect_models, day_aggregate, WORLD_TITLES, WORLD_SUFFIX  # noqa: E402

# condition key -> (add_knowledge, knowledge_type, legend label, colour).
# Labels and colours match timeseries_knowledge_*.png / metrics_knowledge_*.png
# (blue / red / purple / brown) so the knowledge scenarios read the same
# everywhere.
SCENARIOS = {
    "base":           (False, "standard",       "Base", "#2563eb"),
    "knowledge":      (True,  "standard",        "Systems Knowledge", "#dc2626"),
    "misinformation": (True,  "misinformation",  "Misinformation",      "#9467bd"),
    "linear":         (True,  "linear",          "Linear Knowledge",   "#8c564b"),
}
PAPER_MODELS = ("gpt-5-nano", "claude-opus-4-8", "gemini-3.5-flash")
RUNS_PER_SCENARIO = 10


def safe(name: str) -> str:
    return "".join(c if c.isalnum() else "-" for c in name).strip("-")


def short_title(model: str) -> str:
    """Short family name shown in the title (e.g. gpt-5-nano -> GPT)."""
    m = model.lower()
    if m.startswith("gpt"):
        return "GPT"
    if m.startswith("claude"):
        return "Claude"
    if m.startswith("gemini"):
        return "Gemini"
    return model


def plot_model(results_dir, mode, agent, model, scenarios, output_dir, max_days) -> None:
    series = {}
    for cond in scenarios:
        add_k, ktype, _, _ = SCENARIOS[cond]
        groups = collect_models(results_dir, mode, agent, add_k,
                                only_models=[model], knowledge_type=ktype)
        runs = [run for group in groups.values() for run in group]
        if len(runs) != RUNS_PER_SCENARIO:
            raise ValueError(
                f"{model} / {cond}: expected {RUNS_PER_SCENARIO} original-prompt runs, "
                f"found {len(runs)}"
            )
        daily = day_aggregate(runs, max_days)
        if daily.empty or not daily["n_runs"].eq(RUNS_PER_SCENARIO).all():
            raise ValueError(f"{model} / {cond}: expected {RUNS_PER_SCENARIO} runs on every plotted day")
        series[cond] = daily

    fig, (ax_cases, ax_red) = plt.subplots(2, 1, figsize=(14, 9), height_ratios=[2, 1],
                                           sharex=True)
    csv_rows = []
    for cond, g in series.items():
        _, _, label, color = SCENARIOS[cond]
        ax_cases.plot(g["day"], g["actual_outcome"], color=color, lw=2, alpha=0.88, label=label)
        ax_red.plot(g["day"], g["reduction"], color=color, lw=2, alpha=0.88, label=label)
        gg = g.copy(); gg.insert(0, "scenario", cond); gg.insert(0, "model", model)
        csv_rows.append(gg)

    ax_cases.set_ylabel("Cases", fontsize=18, fontweight="bold")
    ax_cases.set_title(f"{WORLD_TITLES.get(mode, mode)} — {short_title(model)}: knowledge scenarios",
                       fontsize=17, fontweight="bold")
    ax_cases.legend(loc="upper right", fontsize=13)
    ax_cases.grid(True, alpha=0.3)
    ax_cases.set_xlim(1, max_days if max_days else None)
    ax_cases.tick_params(axis="y", labelsize=13)
    ax_red.set_ylabel("Transmission Multiplier", fontsize=15, fontweight="bold")
    ax_red.set_ylim(0, 1.1)
    ax_red.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax_red.grid(True, alpha=0.3)
    ax_red.set_xlim(1, max_days if max_days else None)
    ax_red.set_xlabel("Day", fontsize=15)

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir,
                            f"scenarios_{safe(model)}_{WORLD_SUFFIX.get(mode, mode)}_{agent}.png")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    pd.concat(csv_rows, ignore_index=True).to_csv(out_path.replace(".png", ".csv"), index=False)
    print(f"Saved: {out_path} ({RUNS_PER_SCENARIO} runs per scenario)")


def main():
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    p = argparse.ArgumentParser(description="One figure per LLM across knowledge scenarios.")
    p.add_argument("--results-dir", default=os.path.join(repo_root, "results"))
    p.add_argument("--output-dir", default=os.path.join(repo_root, "analysis", "output"))
    p.add_argument("--mode", choices=("world1",), default="world1")
    p.add_argument("--agent", choices=("base",), default="base")
    p.add_argument("--models", nargs="+", choices=PAPER_MODELS, default=PAPER_MODELS)
    p.add_argument("--scenarios", nargs="+",
                   default=list(SCENARIOS), choices=tuple(SCENARIOS),
                   help="The four scenarios in manuscript order")
    p.add_argument("--max-days", type=int, default=365)
    args = p.parse_args()
    if args.scenarios != list(SCENARIOS):
        p.error("--scenarios must be base knowledge misinformation linear for Figure A3")
    max_days = None if args.max_days == 0 else args.max_days

    try:
        for model in args.models:
            plot_model(args.results_dir, args.mode, args.agent, model,
                       args.scenarios, args.output_dir, max_days)
    except ValueError as error:
        p.error(str(error))
    print(f"\nGenerated {len(args.models)} per-model scenario figure(s) in {args.output_dir}")


if __name__ == "__main__":
    main()
