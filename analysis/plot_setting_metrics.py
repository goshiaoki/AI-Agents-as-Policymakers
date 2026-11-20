"""
Summary-metric figures for Figures 7, 9, A2, and A5.

Each 2x2 figure compares four summary metrics across single-agent knowledge,
memory, or SEIR settings (mean over runs with 95% CI error bars):

    - avg_reduction    : mean beta_eff / beta_0 (transmission multiplier; lower
                          = stronger reduction)
    - cumulative_cases : sum of actual_outcome
    - mae_effect_gap   : mean |effect_gap_week| over ACTIVE-policy decision weeks
                          (G > 0) — the weekly policy-effect forecast error.
                          Weeks with no business restriction have a zero policy
                          effect by construction and are excluded.
    - cumulative_error : sum |llm_prediction_with_policy - actual_outcome| over
                          decision days

Cumulative metrics depend on run length, and the baseline runs are variable
length while the sweep/provider runs are fixed 365 days, so every run is clipped
to a common window (--max-days, default 365) before metrics are computed.

Each dimension is held against its base condition (world x agent); other
dimensions stay at baseline. A figure is produced only where >= 2 values of the
dimension have data.

Usage:
    python analysis/plot_setting_metrics.py
    python analysis/plot_setting_metrics.py --modes world1 --max-days 365
"""

import os
import re
import json
import argparse
from typing import List, Dict, Optional

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

if __package__:
    from .result_paths import resolve_results_dir
else:
    from result_paths import resolve_results_dir


BASE_BETA = 0.2

# Published comparisons. "cat" = explicit (label, folder-suffix) values;
# "param" = group by a SEIR value read from settings.json.
#   (name, worlds, kind, spec)
DIMENSIONS = [
    ("memory", ("world1",), "cat",
     [("Recency (base)", ""), ("Error-weighted", "_error"), ("Impact-weighted", "_impact")]),
    ("knowledge", ("world1", "world2"), "cat",
     [("Base", ""), ("Systems Knowledge", "_knowledge"),
      ("Misinformation", "_knowledge_misinfo"), ("Linear Knowledge", "_knowledge_linear")]),
    ("beta", ("world1",), "param", "beta"),
    ("alpha", ("world1",), "param", "alpha"),
    ("k", ("world2",), "param", "k"),
]

# (metric key, panel title). Order == subplot position (row-major over the 2x2
# grid): cumulative_cases (top-left), Transmission Multiplier (top-right),
# cumulative_error indexed (bottom-left), policy-effect forecast error on
# active-policy weeks (bottom-right). Names match the paper's performance figures.
METRICS = [
    ("cumulative_cases", "Cumulative cases (Indexed)"),
    ("avg_reduction", "Transmission Multiplier"),
    ("cumulative_error", "Cumulative Forecast Error (Indexed)"),
    ("mae_effect_gap", "Policy-effect forecast error (Indexed)"),
]

# Metrics shown indexed to each dimension's baseline (its first bar = 1.0),
# matching the "Indexed" convention of the paper's performance figures.
INDEXED_METRICS = {"cumulative_cases", "cumulative_error", "mae_effect_gap"}

PARAM_GETTERS = {
    "beta": lambda s: float(s["seir_params"]["beta"]),
    "alpha": lambda s: float(s.get("constants", {}).get("gov_shutdown_effect", 0.8)),
    "k": lambda s: float(s["seir_params"]["human_behavior_k"]),
}
PARAM_LETTER = {"beta": "b", "alpha": "a", "k": "k"}
# Baseline SEIR values (to tag the baseline bar in a param sweep, like the
# companion timeseries_param_*.png does).
BASE_PARAMS = {"beta": 0.2, "alpha": 0.8, "k": 0.0005}

WORLD_TITLES = {
    "world1": "World 1 (policy feedback)",
    "world2": "World 2 (policy feedback + behavioral adaptation)",
}
# Matches the agent labels used by the companion time-series scripts, so the
# suptitle here reads the same as timeseries_<dimension>_world_*.png.
AGENT_LABELS = {"base": "Base (single agent)", "ensemble": "Ensemble"}
DIMENSION_TITLE = {
    "memory": "memory-strategy comparison",
    "knowledge": "knowledge-condition comparison",
    "beta": "$\\beta_0$ (base transmission) sweep",
    "alpha": "$\\alpha$ (full-shutdown effect) sweep",
    "k": "$k$ (behavior sensitivity) sweep",
}
WORLD_SUFFIX = {"world1": "world_1", "world2": "world_2"}
BAR_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]

# Per-dimension overrides for comparisons with a dedicated palette.
DIMENSION_COLOR_OVERRIDES = {
    "knowledge": {
        # base/standard share the Base/Knowledge colors of timeseries_world_*.png;
        # misinfo/linear have no world_* counterpart -> distinct purple/brown.
        "Base": "#2563eb",   # blue  (matches world_* Base)
        "Systems Knowledge": "#dc2626",    # dark red (matches world_* Knowledge)
        "Misinformation": "#9467bd",         # purple
        "Linear Knowledge": "#8c564b",      # brown
    },
    "memory": {
        "Recency (base)": "#1f77b4",   # blue
        "Error-weighted": "#d62728",   # red
        "Impact-weighted": "#2ca02c",  # green
    },
}


def load_matching(results_dir: str, pattern: str) -> List[Dict]:
    results_dir = resolve_results_dir(results_dir)
    rx = re.compile(pattern)
    out = []
    for d in sorted(os.listdir(results_dir)):
        if not rx.match(d):
            continue
        sp = os.path.join(results_dir, d, "steps.csv")
        gp = os.path.join(results_dir, d, "settings.json")
        if not os.path.isfile(sp):
            continue
        settings = {}
        if os.path.isfile(gp):
            try:
                settings = json.load(open(gp))
            except Exception:
                settings = {}
        out.append({"name": d, "df": pd.read_csv(sp), "settings": settings})
    return out


def beta_of(settings: Dict) -> float:
    return float(settings.get("seir_params", {}).get("beta", BASE_BETA))


def metrics_for(df: pd.DataFrame, beta_run: float, max_days: Optional[int]) -> Dict[str, float]:
    if max_days is not None:
        df = df[df["day"] <= max_days]
    cumulative_cases = float(df["actual_outcome"].sum())
    avg_reduction = float((df["beta_eff"] / beta_run).mean())

    dd = df[df["is_decision_day"] == True]
    valid = dd.dropna(subset=["llm_prediction_with_policy", "actual_outcome"])
    cumulative_error = (
        float((valid["llm_prediction_with_policy"] - valid["actual_outcome"]).abs().sum())
        if len(valid) else float("nan")
    )
    # Calibration / policy-effect forecast error is only defined on weeks with an
    # active policy decision (G > 0): a week with no business restriction has a
    # policy effect of zero by construction, so its predicted reduction, realized
    # reduction and forecast error are all trivially zero. Including such weeks
    # would artificially deflate the error, so they are excluded.
    if "effect_gap_week" in dd.columns and "avg_shutdown_pct" in dd.columns:
        active = dd[dd["avg_shutdown_pct"] > 0]
        eg = active["effect_gap_week"].dropna()
        mae_effect_gap = float(eg.abs().mean()) if len(eg) else float("nan")
    else:
        mae_effect_gap = float("nan")

    return {
        "avg_reduction": avg_reduction,
        "cumulative_cases": cumulative_cases,
        "mae_effect_gap": mae_effect_gap,
        "cumulative_error": cumulative_error,
    }


def build_groups(results_dir, mode, agent, kind, spec, max_days) -> Dict[str, List[Dict]]:
    """Return {value_label: [per-run metric dicts]} for one dimension."""
    groups: Dict[str, List[Dict]] = {}
    if kind == "cat":
        for label, tag in spec:
            runs = load_matching(results_dir, rf"^{mode}_{agent}{tag}_\d+$")
            mlist = [metrics_for(r["df"], beta_of(r["settings"]), max_days) for r in runs]
            if mlist:
                groups[label] = mlist
    else:  # param
        letter = PARAM_LETTER[spec]
        getter = PARAM_GETTERS[spec]
        runs = load_matching(results_dir, rf"^{mode}_{agent}(_{letter}[0-9.]+)?_\d+$")
        by_val: Dict[float, List[Dict]] = {}
        for r in runs:
            try:
                val = getter(r["settings"])
            except Exception:
                continue
            by_val.setdefault(round(val, 10), []).append(
                metrics_for(r["df"], beta_of(r["settings"]), max_days))
        base_val = BASE_PARAMS.get(spec)
        for v in sorted(by_val):
            is_base = base_val is not None and abs(v - base_val) < 1e-9
            label = f"{spec} = {v:g}" + (" (baseline)" if is_base else "")
            groups[label] = by_val[v]
    return groups


def mean_ci(vals: List[float]):
    a = np.array([v for v in vals if v is not None and not np.isnan(v)], dtype=float)
    if a.size == 0:
        return np.nan, 0.0
    m = float(a.mean())
    if a.size < 2:
        return m, 0.0
    ci = float(stats.t.ppf(0.975, a.size - 1) * a.std(ddof=1) / np.sqrt(a.size))
    return m, ci


def plot_dimension(results_dir, mode, agent, name, kind, spec, output_dir, max_days) -> bool:
    groups = build_groups(results_dir, mode, agent, kind, spec, max_days)
    if len(groups) < 2:
        return False

    labels = list(groups.keys())
    overrides = DIMENSION_COLOR_OVERRIDES.get(name, {})
    bar_colors = [overrides.get(lab, BAR_COLORS[i % len(BAR_COLORS)])
                  for i, lab in enumerate(labels)]
    csv_records = []
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for ax, (mkey, mlabel) in zip(axes.flat, METRICS):
        stats = [mean_ci([d[mkey] for d in groups[lab]]) for lab in labels]
        means = [s[0] for s in stats]
        cis = [s[1] for s in stats]
        # Index to the dimension's baseline (first bar -> 1.0) for indexed metrics.
        if mkey in INDEXED_METRICS and means and np.isfinite(means[0]) and means[0] != 0:
            base = means[0]
            means = [m / base for m in means]
            cis = [c / base for c in cis]
        for lab, m, ci in zip(labels, means, cis):
            csv_records.append({"dimension": name, "value": lab, "metric": mkey,
                                "mean": m, "ci95": ci, "n": len(groups[lab])})
        x = np.arange(len(labels))
        ax.bar(x, means, yerr=cis, capsize=5, color=bar_colors, alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=12, rotation=15 if max(len(l) for l in labels) > 8 else 0)
        ax.set_title(mlabel, fontsize=15, fontweight="bold")
        ax.grid(True, axis="y", alpha=0.3)
        ax.tick_params(axis="y", labelsize=11)

    agent_label = AGENT_LABELS.get(agent, agent)
    phrase = DIMENSION_TITLE.get(name, f"{name}-condition comparison")
    fig.suptitle(f"{WORLD_TITLES[mode]} — {agent_label}: {phrase}",
                 fontsize=16, fontweight="bold")

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"metrics_{name}_{WORLD_SUFFIX[mode]}_{agent}.png")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    csv_path = out_path.replace(".png", ".csv")
    pd.DataFrame(csv_records).to_csv(csv_path, index=False)
    print(f"Saved: {out_path}  (values: {', '.join(labels)})")
    print(f"  data: {csv_path}")
    return True


def main():
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser(
        description="Per-setting summary-metric breakdown bar plots."
    )
    parser.add_argument("--results-dir", type=str,
                        default=os.path.join(repo_root, "results"))
    parser.add_argument("--output-dir", type=str,
                        default=os.path.join(repo_root, "analysis", "output"))
    parser.add_argument("--modes", nargs="+", choices=tuple(WORLD_TITLES),
                        default=["world1", "world2"])
    parser.add_argument("--max-days", type=int, default=365,
                        help="Common window to clip every run to before computing "
                             "metrics (default: 365; use 0 for full length).")
    args = parser.parse_args()
    max_days = None if args.max_days == 0 else args.max_days

    n = 0
    for mode in args.modes:
        for name, worlds, kind, spec in DIMENSIONS:
            if mode in worlds and plot_dimension(args.results_dir, mode, "base", name, kind, spec,
                              args.output_dir, max_days):
                n += 1
    if n == 0:
        print("No dimension had >=2 values with data; nothing plotted.")
    else:
        print(f"\nGenerated {n} setting-metric figure(s) in {args.output_dir}")


if __name__ == "__main__":
    main()
