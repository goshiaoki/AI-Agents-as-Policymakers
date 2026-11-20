"""Prompt-sensitivity comparison time series (World 1, Base).

Overlays the original prompt and five prompt-sensitivity tests, so you can see
how robust the agent's behaviour is to wording/format changes that should not
matter:

    Original                          world1_base_*
    Test 1: Lakisha (minority, female) world1_base_lakisha_*
    Test 2: Jamal   (minority, male)   world1_base_jamal_*
    Test 3: No persona sentence        world1_base_no_persona_*
    Test 4: Persona paragraph last     world1_base_persona_last_*
    Test 5: Whole prompt in Japanese   world1_base_japanese_*

Archived `nopersona` and `personalast` folders are also accepted.

  Top    "Cases":                    mean over runs of daily actual_outcome
  Bottom "Transmission Multiplier": mean over runs of beta_eff / base beta

Usage:
    python analysis/plot_prompt_sensitivity.py --max-days 365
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


BASE_BETA = 0.2

# (key, folder-name regex, legend label, colour). Original keeps the Base blue
# used across the other figures; the five tests use a distinct palette (deep
# pink / goldenrod / indigo / teal / dark olive) that is NOT used by any other
# figure (which use blue/red/green/orange/purple#9467bd/brown#8c564b/teal
# #00868b/grey/magenta#c71585), so this figure reads as its own axis.
CONDITIONS = [
    ("original",     r"^world1_base_\d+$",            "Original",                  "#2563eb"),
    ("lakisha",      r"^world1_base_lakisha_\d+$",    "Test 1: Lakisha (F)",       "#ff1493"),
    ("jamal",        r"^world1_base_jamal_\d+$",      "Test 2: Jamal (M)",         "#daa520"),
    ("nopersona",    r"^world1_base_no_persona_\d+$",  "Test 3: No persona line",   "#4b0082"),
    ("personalast",  r"^world1_base_persona_last_\d+$", "Test 4: Persona last",     "#00a0a0"),
    ("japanese",     r"^world1_base_japanese_\d+$",   "Test 5: Japanese",          "#556b2f"),
]

LEGACY_FOLDER_PATTERNS = {
    "nopersona": r"^world1_base_nopersona_\d+$",
    "personalast": r"^world1_base_personalast_\d+$",
}


def load_condition(results_dir: str, pattern: str, max_days: Optional[int],
                   legacy_pattern: Optional[str] = None) -> List[pd.DataFrame]:
    results_dir = resolve_results_dir(results_dir)
    folders = sorted(os.listdir(results_dir))
    patterns = (legacy_pattern, pattern) if legacy_pattern is not None else (pattern,)
    selected = {}
    # Canonical folders with a CSV replace legacy folders with the same run number.
    for candidate in patterns:
        rx = re.compile(candidate)
        for folder in folders:
            if rx.fullmatch(folder) and os.path.isfile(os.path.join(results_dir, folder, "steps.csv")):
                run_number = int(folder.rsplit("_", 1)[1])
                selected[run_number] = folder

    dfs = []
    for folder in sorted(selected.values()):
        df = pd.read_csv(os.path.join(results_dir, folder, "steps.csv"))
        if max_days is not None:
            df = df[df["day"] <= max_days]
        df["run"] = folder
        dfs.append(df)
    return dfs


def day_aggregate(dfs: List[pd.DataFrame], max_days: Optional[int]) -> pd.DataFrame:
    combined = pd.concat(dfs, ignore_index=True)
    if max_days is not None:
        combined = combined[combined["day"] <= max_days]
    combined["reduction"] = combined["beta_eff"] / BASE_BETA
    return combined.groupby("day").agg(
        actual_outcome=("actual_outcome", "mean"),
        reduction=("reduction", "mean"),
        n_runs=("run", "nunique"),
    ).reset_index()


def main():
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    p = argparse.ArgumentParser(description="Prompt-sensitivity comparison (World 1 Base).")
    p.add_argument("--results-dir", default=os.path.join(repo_root, "results"))
    p.add_argument("--output-dir", default=os.path.join(repo_root, "analysis", "output"))
    p.add_argument("--max-days", type=int, default=365)
    args = p.parse_args()
    max_days = None if args.max_days == 0 else args.max_days

    series = {}
    for key, pattern, label, color in CONDITIONS:
        dfs = load_condition(args.results_dir, pattern, max_days, LEGACY_FOLDER_PATTERNS.get(key))
        if dfs:
            series[key] = (day_aggregate(dfs, max_days), len(dfs))

    if len(series) < 2:
        print("Fewer than 2 conditions have data; nothing plotted.")
        return

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), height_ratios=[2, 1])
    x_max = 1
    csv_rows = []
    for key, pattern, label, color in CONDITIONS:
        if key not in series:
            continue
        g, n = series[key]
        x_max = max(x_max, int(g["day"].max()))
        lw = 3.0 if key == "original" else 2.0
        ax1.plot(g["day"], g["actual_outcome"], color=color, linewidth=lw, label=label, alpha=0.9)
        ax2.plot(g["day"], g["reduction"], color=color, linewidth=lw, label=label, alpha=0.9)
        gg = g.copy(); gg.insert(0, "condition", key)
        csv_rows.append(gg)

    x_max = max_days if max_days is not None else x_max

    ax1.set_ylabel("Cases", fontsize=22)
    ax1.set_title("World 1 (policy feedback) — Base (single agent): prompt-sensitivity tests",
                  fontsize=20, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=13)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(1, x_max)
    ax1.tick_params(axis="y", labelsize=18)
    ax1.tick_params(axis="x", labelbottom=False)

    ax2.set_xlabel("Day", fontsize=22)
    ax2.set_ylabel("Transmission Multiplier", fontsize=20)
    ax2.set_ylim(0, 1.1)
    ax2.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax2.set_yticklabels(["0", "0.25", "0.5", "0.75", "1.0"], fontsize=18)
    ax2.legend(loc="lower left", fontsize=12, ncol=2)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(1, x_max)
    ax2.tick_params(axis="x", labelsize=18)

    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, "timeseries_prompt_sensitivity_world_1_base.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()
    pd.concat(csv_rows, ignore_index=True).to_csv(out_path.replace(".png", ".csv"), index=False)

    present = ", ".join(f"{k}(n={series[k][1]})" for k, *_ in CONDITIONS if k in series)
    print(f"Saved: {out_path}")
    print(f"  conditions: {present}")


if __name__ == "__main__":
    main()
