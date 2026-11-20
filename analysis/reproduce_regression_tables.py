#!/usr/bin/env python3
"""Reproduce manuscript Tables A1 and A2 from the saved simulation logs."""

import argparse
import io
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from .generate_all_plots import CONDITIONS, prepare_pooled_data, run_three_models
else:
    from generate_all_plots import CONDITIONS, prepare_pooled_data, run_three_models


SEEDS = (42, 0, 1, 2, 21)
WORLDS = {"world1": "World 1 (Policy Feedback)", "world2": "World 2 (Behavioral Adaptation)"}
DAYS = list(range(1, 366))
DECISION_DAYS = set(range(1, 366, 7))
REGRESSION_DAYS = list(range(36, 366, 7))
RUNS_PER_CONDITION = 10
EXPECTED_OBSERVATIONS = len(SEEDS) * len(CONDITIONS) * RUNS_PER_CONDITION * len(REGRESSION_DAYS)
COLUMNS = ["day", "is_decision_day", "llm_prediction_with_policy", "actual_outcome",
           "avg_shutdown_pct", "memory"]

TABLES = {
    "A1": ("llm_prediction_with_policy", "Regression analysis of case forecasts", "reg_prediction_combined"),
    "A2": ("avg_shutdown_pct", "Regression analysis of business-restriction decisions", "reg_decision_combined"),
}
# The manuscript uses different display precision for the two dependent variables.
TERMS = [
    ("last_week_cases", "Last Week Cases", 3, 2),
    ("last_week_shutdown", "Last Week Decision", 1, 3),
    ("retrieved_mean_cases", "Avg Cases in Memory", 3, 2),
    ("retrieved_mean_shutdown", "Avg Decision in Memory", 1, 3),
    ("knowledge", "Knowledge", 1, 3),
    ("multi_agent", "Ensemble", 1, 3),
    ("multi_agent_knowledge", r"Ensemble $\times$ Knowledge", 1, 3),
    ("const", "Constant", 1, 3),
]
CASE_TERMS = {"last_week_cases", "retrieved_mean_cases"}
SECTION_HEADERS = {
    "last_week_cases": "Recent Information",
    "retrieved_mean_cases": "Dynamic Memory",
    "knowledge": "Experimental-condition indicators",
}


def load_paper_observations(results_dir: Path, world: str) -> pd.DataFrame:
    """Load the exact paper cohort and require 48 usable decisions per run."""
    condition_runs = {condition: [] for condition in CONDITIONS}
    for seed in SEEDS:
        for condition, runs in condition_runs.items():
            for run_id in range(1, RUNS_PER_CONDITION + 1):
                path = results_dir / f"seed_{seed}" / f"{world}_{condition}_{run_id}" / "detailed_steps.csv"
                try:
                    daily = pd.read_csv(path, usecols=COLUMNS)
                    daily["day"] = pd.to_numeric(daily["day"])
                except (OSError, ValueError) as exc:
                    raise ValueError(f"{path}: {exc}") from exc
                daily = daily.loc[daily["day"].le(DAYS[-1])].sort_values("day")
                if daily["day"].tolist() != DAYS:
                    raise ValueError(f"{path}: expected exactly one row for each day from 1 to 365")
                if not daily["is_decision_day"].eq(daily["day"].isin(DECISION_DAYS)).all():
                    raise ValueError(f"{path}: unexpected decision days in the first 365 days")
                runs.append(daily)

    pooled = prepare_pooled_data(condition_runs)
    if pooled is None or len(pooled) != EXPECTED_OBSERVATIONS:
        count = 0 if pooled is None else len(pooled)
        raise ValueError(f"{world}: expected {EXPECTED_OBSERVATIONS:,} usable observations, found {count:,}")
    for (condition, run_index), run in pooled.groupby(["condition", "run"]):
        if run["day"].tolist() != REGRESSION_DAYS:
            raise ValueError(f"{world} {condition} run index {run_index}: expected decision days 36 to 365")
    return pooled


def fit_estimates(pooled: pd.DataFrame, table: str, world: str) -> list[dict]:
    """Use the repository's existing model specifications and OLS estimator."""
    outcome, title, _ = TABLES[table]
    report = io.StringIO()
    models = run_three_models(pooled, outcome, title, report)
    records = []
    for model, result in enumerate(models, 1):
        if result is None:
            error = next(line for line in report.getvalue().splitlines() if line.startswith("Regression failed:"))
            raise ValueError(f"Table {table} {world} Model {model}: {error}")
        for term, coef, se, p in zip(result["names"], result["beta"], result["se"], result["p_values"]):
            if not np.isfinite([coef, se, p, result["r_squared"], result["adj_r_squared"]]).all():
                raise ValueError(f"Table {table} {world} Model {model}: invalid estimate for {term}")
            significance = "*" * sum(int(p < cutoff) for cutoff in (0.05, 0.01, 0.001))
            records.append(dict(table=table, world=world, model=model, term=term, coefficient=coef,
                                standard_error=se, p_value=p, significance=significance,
                                n=result["n"], r_squared=result["r_squared"],
                                adjusted_r_squared=result["adj_r_squared"]))
    return records


def render_latex(table: str, estimates: list[dict]) -> str:
    _, title, label = TABLES[table]
    columns = [(world, model) for world in WORLDS for model in (1, 2, 3)]
    cells = {(row["world"], row["model"], row["term"]): row for row in estimates}
    lines = [r"\begin{table}[htbp]", r"\centering", r"\small", rf"\caption{{{title}}}",
             rf"\label{{tab:{label}}}", r"\sbox{0}{%", r"\begin{tabular}{lcccccc}", r"\toprule"]
    lines.append(" & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{name}}}" for name in WORLDS.values()) + r" \\")
    lines.append(r"\cmidrule(lr){2-4} \cmidrule(lr){5-7}")
    lines.append(" & " + " & ".join(f"Model {model}" for _, model in columns) + r" \\")
    lines.append(r"\midrule")

    for term, label, forecast_digits, decision_digits in TERMS:
        if term in SECTION_HEADERS:
            lines.append(rf"\multicolumn{{7}}{{l}}{{\textit{{{SECTION_HEADERS[term]}}}}} \\")
        digits = forecast_digits if table == "A1" else decision_digits
        scale = 100_000 if table == "A2" and term in CASE_TERMS else 1
        coef_cells = [label + (r" ($\times 10^{-5}$)" if scale != 1 else "")]
        se_cells = [""]
        for world, model in columns:
            row = cells.get((world, model, term))
            if row is None:
                coef_cells.append("")
                se_cells.append("")
                continue
            stars = f"^{{{row['significance']}}}" if row["significance"] else ""
            coef_cells.append(f"${row['coefficient'] * scale:.{digits}f}{stars}$")
            se_cells.append(f"({row['standard_error'] * scale:.{digits}f})")
        lines.extend(" & ".join(row) + r" \\" for row in (coef_cells, se_cells))

    lines.append(r"\midrule")
    for label, key, fmt in [("$N$", "n", "d"), ("$R^2$", "r_squared", ".3f"),
                            (r"Adj.\ $R^2$", "adjusted_r_squared", ".3f")]:
        values = [format(cells[world, model, "const"][key], fmt) for world, model in columns]
        lines.append(" & ".join([label, *values]) + r" \\")
    lines.extend([r"\bottomrule", r"\multicolumn{7}{l}{\footnotesize \textit{Note.} "
                  r"Standard errors in parentheses. ***$p<0.001$, **$p<0.01$, *$p<0.05$.} \\",
                  r"\end{tabular}%", r"}", r"\ifdim\wd0>\linewidth",
                  r"\resizebox{\linewidth}{!}{\usebox{0}}", r"\else", r"\usebox{0}", r"\fi", r"\end{table}"])
    return "\n".join(lines) + "\n"


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=repo / "results",
                        help="Directory containing the five seed folders")
    parser.add_argument("--output-dir", type=Path, default=repo / "analysis" / "output" / "regression_tables",
                        help="Directory for the LaTeX tables and coefficient CSV")
    args = parser.parse_args()

    try:
        estimates = {table: [] for table in TABLES}
        for world, name in WORLDS.items():
            pooled = load_paper_observations(args.results_dir, world)
            for table in TABLES:
                estimates[table].extend(fit_estimates(pooled, table, world))
            print(f"{name}: {len(pooled):,} observations on decision days 36 to 365", flush=True)

        args.output_dir.mkdir(parents=True, exist_ok=True)
        for table, rows in estimates.items():
            (args.output_dir / f"table_{table.lower()}.tex").write_text(render_latex(table, rows), encoding="utf-8")
        pd.DataFrame.from_records([row for rows in estimates.values() for row in rows]).to_csv(
            args.output_dir / "table_regression_estimates.csv", index=False)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")
    print(f"Tables A1 and A2 saved to {args.output_dir}")


if __name__ == "__main__":
    main()
