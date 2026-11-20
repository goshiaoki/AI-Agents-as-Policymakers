#!/usr/bin/env python3
"""
Generate All Plots and Regression Analysis:
AI Agents as Policymakers in Simulated Epidemics

This script generates Figures 2–5 and fits regressions for the selected cohort.
1. Figure 2 & 4: Time series plots (Cases + Transmission Multiplier)
2. Figure 3 & 5: Performance comparison plots (Cumulative Cases, Reduction, Forecast Error)
3. Regression Analysis: Combined regression models for prediction and decision

Usage:
    python analysis/generate_all_plots.py --results-dir results --output-dir analysis/output
    python analysis/generate_all_plots.py --results-dir results/seed_0 --output-dir analysis/output/seed_0

Expected directory structure for results:
    results/seed_42/{mode}_base_{run}/steps.csv
    results/seed_42/{mode}_base_knowledge_{run}/steps.csv
    results/seed_42/{mode}_ensemble_{run}/steps.csv
    results/seed_42/{mode}_ensemble_knowledge_{run}/steps.csv

The grouped results root defaults to seed_42. Other fixed seeds use the same
layout, and older flat result directories are supported.
The mode is "world1" (World 1) or "world2" (World 2).
"""

import os
import re
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from typing import Dict, List, Tuple, Optional

if __package__:
    from .result_paths import resolve_results_dir
else:
    from result_paths import resolve_results_dir

# =============================================================================
# CONSTANTS
# =============================================================================

# Model parameters
BASE_BETA = 0.2
GOV_SHUTDOWN_EFFECT = 0.8
HUMAN_BEHAVIOR_K = 0.0005
MAX_DAYS = 365

# Experimental conditions
CONDITIONS = ["base", "base_knowledge", "ensemble", "ensemble_knowledge"]
CONDITION_LABELS = {
    "base": "Base",
    "base_knowledge": "Knowledge",
    "ensemble": "Ensemble",
    "ensemble_knowledge": "Ensemble with Knowledge"
}

# Colors for time series plots (Figure 2 & 4)
CONDITION_COLORS = {
    "base": "#2563eb",             # Blue
    "base_knowledge": "#dc2626",    # Dark red
    "ensemble": "#FF8800",          # Vivid Orange
    "ensemble_knowledge": "#00CC44" # Vivid Green
}

# Performance plot settings (Figure 3 & 5)
KNOWLEDGE_COLORS = {
    'Base': '#2563eb',      # Blue (Without knowledge)
    'Knowledge': '#dc2626'   # Dark red (With knowledge)
}
KNOWLEDGE_LABELS = {
    'Base': 'Without knowledge',
    'Knowledge': 'With knowledge'
}
KNOWLEDGE_MARKERS = {
    'Base': 'o',
    'Knowledge': 's'
}

# World configurations
WORLDS = {
    "world1": {
        "name": "World 1",
        "title": "World 1 (policy feedback)",
        "behavior_mode": "world1"
    },
    "world2": {
        "name": "World 2",
        "title": "World 2 (policy feedback + behavioral adaptation)",
        "behavior_mode": "world2"
    }
}


# =============================================================================
# DATA LOADING
# =============================================================================

def load_runs(results_dir: str, mode: str, agent_type: str,
              knowledge: bool = False, max_runs: int = 10,
              max_days: int = MAX_DAYS, detailed: bool = False) -> List[pd.DataFrame]:
    """Load all runs for a given condition.

    max_days clips each run to day <= max_days (used by the fixed-horizon plots).
    Pass max_days=None to load the full variable-length run (used by the
    regression, which balances to the shortest run instead).

    detailed=True reads detailed_steps.csv instead of steps.csv so the `memory`
    column (the actual retrieved memories shown to the agent) is available; it
    falls back to steps.csv when a run has no detailed file.
    """
    results_dir = resolve_results_dir(results_dir)
    dfs = []
    suffix = "_knowledge" if knowledge else ""

    for i in range(1, max_runs + 1):
        folder = os.path.join(results_dir, f"{mode}_{agent_type}{suffix}_{i}")
        path = os.path.join(folder, "detailed_steps.csv") if detailed else os.path.join(folder, "steps.csv")
        if detailed and not os.path.exists(path):
            path = os.path.join(folder, "steps.csv")  # fall back
        if os.path.exists(path):
            df = pd.read_csv(path)
            if max_days is not None:
                df = df[df['day'] <= max_days]
            df['run'] = i
            dfs.append(df)

    return dfs


def load_all_data(results_dir: str, modes: List[str],
                  max_days: int = MAX_DAYS,
                  detailed: bool = False) -> Dict[str, Dict[str, List[pd.DataFrame]]]:
    """Load all simulation data for all modes and conditions.

    max_days clips each run (default MAX_DAYS). Pass None for full-length runs.
    detailed=True loads detailed_steps.csv (with the `memory` column) for the
    regression's retrieved-memory variables.
    """
    all_data = {}

    for mode in modes:
        all_data[mode] = {}
        for cond in CONDITIONS:
            if cond == "base":
                dfs = load_runs(results_dir, mode, "base", knowledge=False, max_days=max_days, detailed=detailed)
            elif cond == "base_knowledge":
                dfs = load_runs(results_dir, mode, "base", knowledge=True, max_days=max_days, detailed=detailed)
            elif cond == "ensemble":
                dfs = load_runs(results_dir, mode, "ensemble", knowledge=False, max_days=max_days, detailed=detailed)
            else:  # ensemble_knowledge
                dfs = load_runs(results_dir, mode, "ensemble", knowledge=True, max_days=max_days, detailed=detailed)
            all_data[mode][cond] = dfs

    return all_data


# =============================================================================
# METRIC CALCULATIONS
# =============================================================================

def calculate_reduction_in_transmission(shutdown_pct: float, actual_cases: float, 
                                        mode: str) -> float:
    """Calculate reduction in transmission based on behavior mode."""
    gov = 1 - GOV_SHUTDOWN_EFFECT * shutdown_pct
    
    if mode == "world1":
        return gov
    elif mode == "world2":
        human = 1.0 / (1.0 + HUMAN_BEHAVIOR_K * actual_cases)
        return gov * human
    else:
        raise ValueError(f"Invalid mode: {mode}")


def calculate_run_metrics(df: pd.DataFrame) -> Dict[str, float]:
    """Calculate summary metrics for a single simulation run."""
    decision_days = df[df['is_decision_day'] == True].copy()

    # Cumulative prediction error
    if 'llm_prediction_with_policy' in decision_days.columns and 'actual_outcome' in decision_days.columns:
        valid = decision_days.dropna(subset=['llm_prediction_with_policy', 'actual_outcome'])
        if len(valid) == 0:
            cumulative_error = np.nan
        else:
            cumulative_error = np.abs(valid['llm_prediction_with_policy'] - valid['actual_outcome']).sum()
    else:
        cumulative_error = np.nan
    
    # Cumulative cases
    cumulative_cases = df['actual_outcome'].sum() if 'actual_outcome' in df.columns else np.nan
    
    # Average shutdown
    avg_shutdown = df['avg_shutdown_pct'].mean() if 'avg_shutdown_pct' in df.columns else np.nan
    
    # Average beta_eff / reduction
    avg_beta_eff = df['beta_eff'].mean() if 'beta_eff' in df.columns else np.nan
    avg_reduction = avg_beta_eff / BASE_BETA if not np.isnan(avg_beta_eff) else np.nan

    # Weekly-horizon forecast-error metrics on decision days. effect_gap_week is
    # only defined when the agent made an LLM forecast, so aggregate over finite
    # values. We report both the signed mean (bias) and the mean absolute error
    # (magnitude): a near-zero signed mean can hide large two-sided errors.
    # (Older runs lack the column, hence the column guard.)
    def _gap_stats(col, shutdown_only: bool = False):
        if col in decision_days.columns:
            source = decision_days
            if shutdown_only:
                if 'avg_shutdown_pct' not in source.columns:
                    return np.nan, np.nan
                source = source[source['avg_shutdown_pct'] > 0]
            vals = source[col].replace([np.inf, -np.inf], np.nan).dropna()
            if len(vals) > 0:
                return vals.mean(), vals.abs().mean()
        return np.nan, np.nan

    avg_effect_gap_week, mae_effect_gap_week = _gap_stats('effect_gap_week')
    _, mae_effect_gap_week_shutdown_only = _gap_stats('effect_gap_week', shutdown_only=True)
    # Normalized version: error as a fraction of the no-policy case level.
    avg_effect_gap_week_norm, mae_effect_gap_week_norm = _gap_stats('effect_gap_week_norm')
    _, mae_effect_gap_week_norm_shutdown_only = _gap_stats(
        'effect_gap_week_norm', shutdown_only=True)

    return {
        'cumulative_error': cumulative_error,
        'cumulative_cases': cumulative_cases,
        'avg_shutdown': avg_shutdown,
        'avg_reduction': avg_reduction,
        'effect_gap_week': avg_effect_gap_week,
        'mae_effect_gap_week': mae_effect_gap_week,
        'mae_effect_gap_week_shutdown_only': mae_effect_gap_week_shutdown_only,
        'effect_gap_week_norm': avg_effect_gap_week_norm,
        'mae_effect_gap_week_norm': mae_effect_gap_week_norm,
        'mae_effect_gap_week_norm_shutdown_only': mae_effect_gap_week_norm_shutdown_only,
    }


def compute_condition_stats(dfs: List[pd.DataFrame], metric: str) -> Dict[str, float]:
    """Compute mean, min, max statistics for a condition."""
    values = []
    for df in dfs:
        metrics = calculate_run_metrics(df)
        if not np.isnan(metrics[metric]):
            values.append(metrics[metric])
    
    if not values:
        return {'mean': np.nan, 'min': np.nan, 'max': np.nan, 'std': np.nan}
    
    return {
        'mean': np.mean(values),
        'min': np.min(values),
        'max': np.max(values),
        'std': np.std(values)
    }


def build_time_series_figure_data(
    all_data_by_world: Dict[str, Dict[str, List[pd.DataFrame]]]
) -> pd.DataFrame:
    """Build the processed data used by the time-series figures."""
    rows = []

    for mode, all_data in all_data_by_world.items():
        world_name = WORLDS[mode]["name"]
        world_suffix = world_name.lower().replace(" ", "_")
        figure_file = f"timeseries_{world_suffix}.png"

        for cond in CONDITIONS:
            dfs = all_data[cond]
            if not dfs:
                continue

            combined = pd.concat(dfs, ignore_index=True)
            grouped = combined.groupby('day').agg({
                'actual_outcome': 'mean',
                'avg_shutdown_pct': 'mean'
            }).reset_index()
            grouped['reduction'] = grouped.apply(
                lambda row: calculate_reduction_in_transmission(
                    row['avg_shutdown_pct'], row['actual_outcome'], mode
                ), axis=1
            )

            for _, row in grouped.iterrows():
                rows.append({
                    'figure': figure_file,
                    'figure_type': 'time_series',
                    'world': world_name,
                    'mode': mode,
                    'condition': cond,
                    'condition_label': CONDITION_LABELS[cond],
                    'day': int(row['day']),
                    'actual_outcome_mean': row['actual_outcome'],
                    'avg_shutdown_pct_mean': row['avg_shutdown_pct'],
                    'reduction': row['reduction'],
                })

    return pd.DataFrame(rows)


def performance_plot_output(
    metric: str, mode: str, shared_ylim: Tuple[float, float]
) -> Tuple[str, Tuple[float, float]]:
    """Return the manuscript filename and y-axis range for a performance plot."""
    world_suffix = WORLDS[mode]["name"].lower().replace(" ", "_")
    if metric == "avg_reduction" and mode == "world2":
        return f"{metric}_{world_suffix}_ylim0.6-0.7.png", (0.6, 0.7)
    if metric == "mae_effect_gap_week_shutdown_only":
        ylim = (0, 150) if mode == "world2" else shared_ylim
        return f"{metric}_{world_suffix}_titled.png", ylim
    return f"{metric}_{world_suffix}.png", shared_ylim


def build_performance_figure_data(
    all_data_by_world: Dict[str, Dict[str, List[pd.DataFrame]]],
    metrics: List[Tuple[str, str, bool]]
) -> pd.DataFrame:
    """Build the processed data used by the performance comparison figures."""
    rows = []

    for metric, metric_label, indexed in metrics:
        shared_ylim = compute_shared_ylim(all_data_by_world, metric, indexed)

        for mode, all_data in all_data_by_world.items():
            world_name = WORLDS[mode]["name"]
            figure_file, plot_ylim = performance_plot_output(metric, mode, shared_ylim)

            stats_by_cond = {
                cond: compute_condition_stats(all_data[cond], metric)
                for cond in CONDITIONS
            }
            baseline = _safe_index_baseline(stats_by_cond, indexed)

            for cond in CONDITIONS:
                cond_stats = stats_by_cond[cond]
                mean = cond_stats['mean']
                minimum = cond_stats['min']
                maximum = cond_stats['max']
                std = cond_stats['std']

                if cond.startswith('base'):
                    agent_type = 'Single agent'
                    x_position = 0
                else:
                    agent_type = 'Ensemble'
                    x_position = 1

                has_knowledge = cond.endswith('knowledge')
                knowledge_label = (
                    KNOWLEDGE_LABELS['Knowledge'] if has_knowledge
                    else KNOWLEDGE_LABELS['Base']
                )

                if np.isfinite(mean):
                    plotted_mean = mean / baseline
                    yerr_lower = (mean - minimum) / baseline
                    yerr_upper = (maximum - mean) / baseline
                else:
                    plotted_mean = np.nan
                    yerr_lower = np.nan
                    yerr_upper = np.nan

                rows.append({
                    'figure': figure_file,
                    'figure_type': 'performance',
                    'world': world_name,
                    'mode': mode,
                    'metric': metric,
                    'metric_label': metric_label,
                    'indexed': indexed,
                    'baseline': baseline,
                    'condition': cond,
                    'condition_label': CONDITION_LABELS[cond],
                    'agent_type': agent_type,
                    'knowledge_label': knowledge_label,
                    'x_position': x_position,
                    'mean': mean,
                    'min': minimum,
                    'max': maximum,
                    'std': std,
                    'plotted_mean': plotted_mean,
                    'plotted_yerr_lower': yerr_lower,
                    'plotted_yerr_upper': yerr_upper,
                    'plot_ylim_min': plot_ylim[0],
                    'plot_ylim_max': plot_ylim[1],
                })

    return pd.DataFrame(rows)


def _safe_index_baseline(stats: Dict[str, Dict[str, float]], indexed: bool) -> float:
    """Return a finite, non-zero baseline for indexed plots."""
    if not indexed:
        return 1.0

    baseline = stats['base']['mean']
    if not np.isfinite(baseline) or baseline == 0:
        return 1.0
    return baseline


# =============================================================================
# FIGURE 2 & 4: TIME SERIES PLOTS
# =============================================================================

def create_time_series_plot(all_data: Dict[str, List[pd.DataFrame]], 
                            mode: str, title: str, output_path: str):
    """
    Create time series plot with two panels:
    - Top: Cases over time for all 4 conditions
    - Bottom: Transmission Multiplier over time
    
    Matches Figure 2 & 4 in the paper.
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), height_ratios=[2, 1])
    
    has_data = False
    
    for cond in CONDITIONS:
        dfs = all_data[cond]
        if not dfs:
            continue
        
        has_data = True
        
        # Combine all runs
        combined = pd.concat(dfs, ignore_index=True)
        
        # Group by day and calculate mean
        grouped = combined.groupby('day').agg({
            'actual_outcome': 'mean',
            'avg_shutdown_pct': 'mean'
        }).reset_index()
        
        # Calculate reduction in transmission
        grouped['reduction'] = grouped.apply(
            lambda row: calculate_reduction_in_transmission(
                row['avg_shutdown_pct'], row['actual_outcome'], mode
            ), axis=1
        )
        
        # Top panel: Cases (solid line)
        ax1.plot(grouped['day'], grouped['actual_outcome'],
                 color=CONDITION_COLORS[cond], linewidth=2, 
                 label=CONDITION_LABELS[cond], alpha=0.8)
        
        # Bottom panel: Transmission Multiplier
        ax2.plot(grouped['day'], grouped['reduction'],
                 color=CONDITION_COLORS[cond], linewidth=2,
                 label=CONDITION_LABELS[cond], alpha=0.8)
    
    if not has_data:
        plt.close()
        print(f"No data available for {mode}")
        return
    
    # Top panel formatting (sized for publication)
    ax1.set_ylabel('Cases', fontsize=22)
    ax1.set_title(title, fontsize=26, fontweight='bold')
    ax1.legend(loc='upper left', fontsize=16, ncol=2)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(1, MAX_DAYS)
    ax1.tick_params(axis='y', labelsize=18)
    ax1.tick_params(axis='x', labelbottom=False)  # Hide x-axis labels (shared with bottom)
    
    # Bottom panel formatting (sized for publication)
    ax2.set_xlabel('Day', fontsize=22)
    ax2.set_ylabel('Transmission Multiplier', fontsize=22)
    ax2.set_ylim(0, 1.1)
    ax2.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax2.set_yticklabels(['0', '0.25', '0.5', '0.75', '1.0'], fontsize=18)
    ax2.legend(loc='lower left', fontsize=16)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(1, MAX_DAYS)
    ax2.tick_params(axis='x', labelsize=18)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


# =============================================================================
# FIGURE 3 & 5: PERFORMANCE COMPARISON PLOTS
# =============================================================================

def create_performance_plot(all_data: Dict[str, List[pd.DataFrame]],
                            metric: str, metric_label: str, 
                            output_path: str, 
                            indexed: bool = True,
                            ylim: Optional[Tuple[float, float]] = None):
    """
    Create performance comparison plot (Figure 3 & 5).
    X-axis: Single agent vs Ensemble
    Lines: With/Without knowledge
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Calculate statistics for each condition
    stats = {}
    for cond in CONDITIONS:
        dfs = all_data[cond]
        stats[cond] = compute_condition_stats(dfs, metric)
    
    # Get baseline for indexing
    baseline = _safe_index_baseline(stats, indexed)
    
    x_positions = {'Single agent': 0, 'Multi agent': 1}
    
    for knowledge in ['Base', 'Knowledge']:
        # Map to conditions
        if knowledge == 'Base':
            single_cond = 'base'
            multi_cond = 'ensemble'
        else:
            single_cond = 'base_knowledge'
            multi_cond = 'ensemble_knowledge'
        
        single_stats = stats[single_cond]
        multi_stats = stats[multi_cond]
        
        # Skip if no data
        if not np.isfinite(single_stats['mean']) or not np.isfinite(multi_stats['mean']):
            continue
        
        # X and Y values (indexed by baseline if indexed=True)
        x = [x_positions['Single agent'], x_positions['Multi agent']]
        y = [single_stats['mean'] / baseline, multi_stats['mean'] / baseline]
        
        # Error bars (min to max, also indexed)
        yerr_lower = [(single_stats['mean'] - single_stats['min']) / baseline,
                      (multi_stats['mean'] - multi_stats['min']) / baseline]
        yerr_upper = [(single_stats['max'] - single_stats['mean']) / baseline,
                      (multi_stats['max'] - multi_stats['mean']) / baseline]

        if not np.all(np.isfinite(y + yerr_lower + yerr_upper)):
            continue
        
        # Plot line connecting the points
        ax.plot(x, y,
                color=KNOWLEDGE_COLORS[knowledge],
                linestyle='-',
                linewidth=2,
                marker=KNOWLEDGE_MARKERS[knowledge],
                markersize=12,
                label=KNOWLEDGE_LABELS[knowledge],
                zorder=3)
        
        # Plot error bars (min/max range)
        ax.errorbar(x, y,
                    yerr=[yerr_lower, yerr_upper],
                    color=KNOWLEDGE_COLORS[knowledge],
                    capsize=8,
                    capthick=2,
                    elinewidth=2,
                    fmt='none',
                    zorder=2)
    
    # Add horizontal line at y=1 (baseline) only if indexed
    if indexed:
        ax.axhline(y=1, color='gray', linestyle='--', linewidth=1, alpha=0.7)
    
    # Formatting
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Single agent', 'Ensemble'], fontsize=22)
    ax.tick_params(axis='y', labelsize=20)
    ax.grid(axis='y', alpha=0.3)
    ax.set_xlim(-0.5, 1.5)
    
    if ylim is not None and np.all(np.isfinite(ylim)) and ylim[1] > ylim[0]:
        ax.set_ylim(ylim)
    else:
        ax.set_ylim(0, 1)
    
    ax.legend(fontsize=18, loc='best')
    
    title_suffix = ' (Indexed)' if indexed else ''
    ax.set_title(f'{metric_label}{title_suffix}', fontsize=24, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def compute_shared_ylim(all_data_by_world: Dict[str, Dict[str, List[pd.DataFrame]]], 
                        metric: str, indexed: bool = True) -> Tuple[float, float]:
    """Compute shared Y-axis limits across both worlds."""
    y_min = float('inf')
    y_max = float('-inf')
    
    for mode, all_data in all_data_by_world.items():
        stats = {}
        for cond in CONDITIONS:
            stats[cond] = compute_condition_stats(all_data[cond], metric)
        
        baseline = _safe_index_baseline(stats, indexed)

        for cond in CONDITIONS:
            if not np.isfinite(stats[cond]['mean']):
                continue
            val_min = stats[cond]['min'] / baseline
            val_max = stats[cond]['max'] / baseline
            if not np.isfinite(val_min) or not np.isfinite(val_max):
                continue
            y_min = min(y_min, val_min)
            y_max = max(y_max, val_max)

    # Add padding. Existing nonnegative metrics start from 0; signed metrics
    # such as effect_gap keep both sides of the axis visible.
    if not np.isfinite(y_min) or not np.isfinite(y_max):
        return (0, 1)
    if y_max == y_min:
        padding = max(abs(y_max) * 0.1, 1.0)
    else:
        padding = (y_max - y_min) * 0.1

    if y_min < 0:
        return (y_min - padding, y_max + padding)
    if y_max <= 0:
        return (y_min - padding, 0)
    return (0, y_max + padding)


# =============================================================================
# REGRESSION ANALYSIS
# =============================================================================

def ols_regression(y: np.ndarray, X: np.ndarray, feature_names: List[str]) -> Dict:
    """
    Perform OLS regression using numpy/scipy.
    Returns a dictionary with regression results.
    """
    # Add constant
    X_with_const = np.column_stack([np.ones(len(X)), X])
    all_names = ['const'] + list(feature_names)

    n = len(y)
    k = X_with_const.shape[1]

    # OLS: beta = (X'X)^-1 X'y
    XtX = X_with_const.T @ X_with_const
    XtX_inv = np.linalg.inv(XtX)
    beta = XtX_inv @ X_with_const.T @ y

    # Predictions and residuals
    y_pred = X_with_const @ beta
    residuals = y - y_pred

    # Sum of squares
    ss_res = np.sum(residuals ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)

    # R-squared
    r_squared = 1 - ss_res / ss_tot
    adj_r_squared = 1 - (1 - r_squared) * (n - 1) / (n - k)

    # Standard errors
    mse = ss_res / (n - k)
    var_beta = mse * np.diag(XtX_inv)
    se_beta = np.sqrt(var_beta)

    # t-statistics and p-values
    t_stats = beta / se_beta
    p_values = 2 * (1 - stats.t.cdf(np.abs(t_stats), n - k))

    # Confidence intervals (95%)
    t_crit = stats.t.ppf(0.975, n - k)
    ci_low = beta - t_crit * se_beta
    ci_high = beta + t_crit * se_beta

    # F-statistic
    ss_reg = ss_tot - ss_res
    ms_reg = ss_reg / (k - 1)
    ms_res = ss_res / (n - k)
    f_stat = ms_reg / ms_res
    f_pvalue = 1 - stats.f.cdf(f_stat, k - 1, n - k)

    return {
        'n': n,
        'k': k,
        'beta': beta,
        'se': se_beta,
        't_stats': t_stats,
        'p_values': p_values,
        'ci_low': ci_low,
        'ci_high': ci_high,
        'r_squared': r_squared,
        'adj_r_squared': adj_r_squared,
        'f_stat': f_stat,
        'f_pvalue': f_pvalue,
        'names': all_names,
        'y_pred': y_pred,
        'residuals': residuals
    }


def format_regression_output(results: Dict, dv_name: str = "y") -> str:
    """Format regression results similar to statsmodels output."""
    output = []
    output.append("                            OLS Regression Results                            ")
    output.append("=" * 78)
    output.append(f"Dep. Variable:          {dv_name:>10s}   R-squared:                       {results['r_squared']:.3f}")
    output.append(f"Model:                          OLS   Adj. R-squared:                  {results['adj_r_squared']:.3f}")
    output.append(f"Method:               Least Squares   F-statistic:                     {results['f_stat']:.1f}")
    output.append(f"No. Observations:              {results['n']:4d}   Prob (F-statistic):           {results['f_pvalue']:.2e}")
    output.append(f"Df Residuals:                  {results['n'] - results['k']:4d}")
    output.append(f"Df Model:                      {results['k'] - 1:4d}")
    output.append("=" * 92)
    output.append(f"{'':28s}{'coef':>10s}{'std err':>12s}{'t':>10s}{'P>|t|':>10s}{'[0.025':>12s}{'0.975]':>12s}")
    output.append("-" * 92)

    for i, name in enumerate(results['names']):
        coef = results['beta'][i]
        se = results['se'][i]
        t = results['t_stats'][i]
        p = results['p_values'][i]
        ci_l = results['ci_low'][i]
        ci_h = results['ci_high'][i]

        # Format coefficient
        if abs(coef) < 0.001:
            coef_str = f"{coef:.3e}"
        else:
            coef_str = f"{coef:.4f}"

        # Format SE
        if abs(se) < 0.001:
            se_str = f"{se:.2e}"
        else:
            se_str = f"{se:.3f}"

        output.append(f"{name:28s}{coef_str:>10s}{se_str:>12s}{t:>10.3f}{p:>10.3f}{ci_l:>12.3f}{ci_h:>12.3f}")

    output.append("=" * 92)
    return "\n".join(output)


# Each retrieved memory is logged as "... the number of cases was C and your
# shutdown level was S%." (memory.py MemoryEntry.to_string).
_MEMORY_RE = re.compile(r"cases was ([\d.]+) and your shutdown level was (\d+)%")


def _parse_retrieved_memories(text) -> Tuple[float, float]:
    """Mean (cases, shutdown-fraction) over the memories ACTUALLY retrieved and
    shown to the agent that week, parsed from the logged `memory` string.

    Shutdown is logged as a percent and returned as a 0-1 fraction so it matches
    avg_shutdown_pct / last_week_shutdown. Returns (nan, nan) when nothing was
    retrieved (e.g. before the first real decision)."""
    if not isinstance(text, str):
        return (np.nan, np.nan)
    matches = _MEMORY_RE.findall(text)
    if not matches:
        return (np.nan, np.nan)
    cases = np.array([float(c) for c, _ in matches])
    shutdown = np.array([float(s) for _, s in matches])
    return (float(cases.mean()), float(shutdown.mean() / 100.0))


def prepare_pooled_data(condition_dfs: Dict[str, List[pd.DataFrame]]) -> Optional[pd.DataFrame]:
    """Prepare pooled data from all conditions with dummy variables."""
    all_data = []

    for cond in CONDITIONS:
        dfs = condition_dfs[cond]
        if not dfs:
            continue

        # Determine dummy variables based on condition
        knowledge = 1 if cond in ["base_knowledge", "ensemble_knowledge"] else 0
        multi_agent = 1 if cond in ["ensemble", "ensemble_knowledge"] else 0
        multi_agent_knowledge = 1 if cond == "ensemble_knowledge" else 0

        for run_idx, df in enumerate(dfs):
            decision_data = df[df['is_decision_day'] == True].copy()
            if len(decision_data) == 0:
                continue

            # Create lagged variables within each run
            decision_data = decision_data.sort_values(['day']).reset_index(drop=True)
            decision_data['last_week_cases'] = decision_data['actual_outcome'].shift(1)
            decision_data['last_week_shutdown'] = decision_data['avg_shutdown_pct'].shift(1)

            # Memory variables from the ACTUAL retrieved memories shown to the
            # agent that week (parsed from the logged `memory` text), not a
            # rolling average of the run's own trajectory. The retrieved set is
            # already past-only (the current week is recorded after the
            # decision), so no shift is needed.
            if 'memory' in decision_data.columns:
                parsed = decision_data['memory'].apply(_parse_retrieved_memories)
                decision_data['retrieved_mean_cases'] = parsed.apply(lambda t: t[0])
                decision_data['retrieved_mean_shutdown'] = parsed.apply(lambda t: t[1])
            else:
                decision_data['retrieved_mean_cases'] = np.nan
                decision_data['retrieved_mean_shutdown'] = np.nan

            # Add dummy variables
            decision_data['knowledge'] = knowledge
            decision_data['multi_agent'] = multi_agent
            decision_data['multi_agent_knowledge'] = multi_agent_knowledge
            decision_data['condition'] = cond
            decision_data['run'] = run_idx

            all_data.append(decision_data)

    if not all_data:
        return None

    # Balance the panel to the SHORTEST run: under the variable-length stopping
    # rule, runs end on different days, so a naive pool over-weights long runs.
    # Cap every run at the shortest run's last decision day -> the longest common
    # window in which all runs are present (longer than a fixed 365 when runs run
    # past it; lags are computed before this cap so the early rows keep them).
    common_max_day = min(d['day'].max() for d in all_data)
    all_data = [d[d['day'] <= common_max_day] for d in all_data]

    pooled = pd.concat(all_data, ignore_index=True)
    pooled = pooled.dropna(subset=['llm_prediction_with_policy', 'last_week_cases',
                                   'last_week_shutdown', 'retrieved_mean_shutdown', 'retrieved_mean_cases'])
    return pooled


def run_three_models(pooled: pd.DataFrame, dv_column: str, dv_name: str, f) -> Tuple:
    """Run the 3 regression models and write results."""

    y = pooled[dv_column].values

    # Model 1: Last week cases, Last week shutdown
    f.write("=" * 80 + "\n")
    f.write("MODEL 1: Basic Lagged Variables\n")
    f.write("=" * 80 + "\n")
    f.write("IVs: last_week_cases, last_week_shutdown\n\n")

    feature_names_1 = ['last_week_cases', 'last_week_shutdown']
    X_1 = pooled[feature_names_1].values

    try:
        results_1 = ols_regression(y, X_1, feature_names_1)
        f.write(format_regression_output(results_1, dv_name))
        f.write("\n\n")
    except Exception as e:
        f.write(f"Regression failed: {str(e)}\n\n")
        results_1 = None

    # Model 2: Model 1 + Memory variables
    f.write("=" * 80 + "\n")
    f.write("MODEL 2: Lagged + Memory Variables\n")
    f.write("=" * 80 + "\n")
    f.write("IVs: last_week_cases, last_week_shutdown, retrieved_mean_shutdown, retrieved_mean_cases\n")
    f.write("     (retrieved_* = mean over the memories actually retrieved and shown to the agent)\n\n")

    feature_names_2 = ['last_week_cases', 'last_week_shutdown', 'retrieved_mean_shutdown', 'retrieved_mean_cases']
    X_2 = pooled[feature_names_2].values

    try:
        results_2 = ols_regression(y, X_2, feature_names_2)
        f.write(format_regression_output(results_2, dv_name))
        f.write("\n\n")
    except Exception as e:
        f.write(f"Regression failed: {str(e)}\n\n")
        results_2 = None

    # Model 3: Model 2 + Dummy variables
    f.write("=" * 80 + "\n")
    f.write("MODEL 3: Full Model with Treatment Dummies\n")
    f.write("=" * 80 + "\n")
    f.write("IVs: last_week_cases, last_week_shutdown, retrieved_mean_shutdown, retrieved_mean_cases,\n")
    f.write("     knowledge, multi_agent, multi_agent_knowledge\n\n")
    f.write("Dummy variable coding:\n")
    f.write("  retrieved_* = mean over the memories actually retrieved and shown to the agent\n")
    f.write("  knowledge = 1 if condition uses knowledge (Knowledge, Ensemble+Know)\n")
    f.write("  multi_agent = 1 if condition uses multi-agent (Ensemble, Ensemble+Know)\n")
    f.write("  multi_agent_knowledge = 1 if condition is Ensemble+Know (interaction term)\n\n")

    feature_names_3 = ['last_week_cases', 'last_week_shutdown', 'retrieved_mean_shutdown', 'retrieved_mean_cases',
                       'knowledge', 'multi_agent', 'multi_agent_knowledge']
    X_3 = pooled[feature_names_3].values

    try:
        results_3 = ols_regression(y, X_3, feature_names_3)
        f.write(format_regression_output(results_3, dv_name))
        f.write("\n\n")
    except Exception as e:
        f.write(f"Regression failed: {str(e)}\n\n")
        results_3 = None

    # Model comparison summary
    f.write("=" * 80 + "\n")
    f.write("MODEL COMPARISON SUMMARY\n")
    f.write("=" * 80 + "\n\n")
    f.write(f"{'Model':<10}{'R-squared':>12}{'Adj R-sq':>12}{'F-stat':>12}{'N':>8}\n")
    f.write("-" * 54 + "\n")

    if results_1:
        f.write(f"{'Model 1':<10}{results_1['r_squared']:>12.4f}{results_1['adj_r_squared']:>12.4f}{results_1['f_stat']:>12.1f}{results_1['n']:>8}\n")
    if results_2:
        f.write(f"{'Model 2':<10}{results_2['r_squared']:>12.4f}{results_2['adj_r_squared']:>12.4f}{results_2['f_stat']:>12.1f}{results_2['n']:>8}\n")
    if results_3:
        f.write(f"{'Model 3':<10}{results_3['r_squared']:>12.4f}{results_3['adj_r_squared']:>12.4f}{results_3['f_stat']:>12.1f}{results_3['n']:>8}\n")

    f.write("\n")

    # R-squared change
    if results_1 and results_2:
        r2_change_1_2 = results_2['r_squared'] - results_1['r_squared']
        f.write(f"R-squared change (Model 1 -> Model 2): {r2_change_1_2:.4f}\n")
    if results_2 and results_3:
        r2_change_2_3 = results_3['r_squared'] - results_2['r_squared']
        f.write(f"R-squared change (Model 2 -> Model 3): {r2_change_2_3:.4f}\n")

    f.write("\n" + "=" * 80 + "\n")

    return results_1, results_2, results_3


def run_regression_analysis(all_data: Dict[str, Dict[str, List[pd.DataFrame]]], 
                            output_dir: str):
    """Run combined regression analysis with 3 models for both worlds."""
    
    worlds = [
        ("world1", "World 1 (Policy Feedback)"),
        ("world2", "World 2 (Behavioral Adaptation)")
    ]

    for mode, world_name in worlds:
        print(f"\n{'='*60}")
        print(f"Running Regression Analysis for {world_name}")
        print(f"{'='*60}")

        condition_dfs = all_data[mode]

        # Prepare pooled data
        pooled = prepare_pooled_data(condition_dfs)
        if pooled is None or len(pooled) == 0:
            print(f"  No data available for {world_name}")
            continue

        # Count observations per condition
        condition_counts = {}
        for cond in CONDITIONS:
            count = len(pooled[pooled['condition'] == cond])
            condition_counts[cond] = count

        total_obs = len(pooled)
        win_lo, win_hi = int(pooled['day'].min()), int(pooled['day'].max())
        window_note = (f"Regression window (balanced to shortest run): "
                       f"days {win_lo}-{win_hi}")
        print(f"  Total observations: {total_obs}  |  {window_note}")
        for cond in CONDITIONS:
            print(f"    {CONDITION_LABELS[cond]}: {condition_counts.get(cond, 0)}")

        # Save pooled data to CSV
        csv_path = os.path.join(output_dir, f"regression_data_{mode}.csv")
        pooled.to_csv(csv_path, index=False)
        print(f"  Saved data: {csv_path}")

        # === LLM Prediction Analysis ===
        report_path = os.path.join(output_dir, f"regression_{mode}_prediction.txt")
        with open(report_path, 'w') as f:
            f.write("=" * 80 + "\n")
            f.write(f"REGRESSION ANALYSIS REPORT - {world_name} - LLM Prediction\n")
            f.write("=" * 80 + "\n\n")
            f.write(f"Behavior Mode: {mode}\n")
            f.write(f"DV: llm_prediction_with_policy\n")
            f.write("=" * 80 + "\n\n")

            f.write("--- Data Information ---\n")
            f.write(f"Total Observations: {total_obs}\n")
            f.write(f"{window_note}\n")
            for cond in CONDITIONS:
                f.write(f"  {CONDITION_LABELS[cond]}: {condition_counts.get(cond, 0)} observations\n")
            f.write("\n")

            run_three_models(pooled, 'llm_prediction_with_policy', 'llm_pred', f)

        print(f"  Saved: {report_path}")

        # === Decision (Shutdown) Analysis ===
        report_path = os.path.join(output_dir, f"regression_{mode}_decision.txt")
        with open(report_path, 'w') as f:
            f.write("=" * 80 + "\n")
            f.write(f"REGRESSION ANALYSIS REPORT - {world_name} - Decision (Shutdown)\n")
            f.write("=" * 80 + "\n\n")
            f.write(f"Behavior Mode: {mode}\n")
            f.write(f"DV: avg_shutdown_pct\n")
            f.write("=" * 80 + "\n\n")

            f.write("--- Data Information ---\n")
            f.write(f"Total Observations: {total_obs}\n")
            f.write(f"{window_note}\n")
            for cond in CONDITIONS:
                f.write(f"  {CONDITION_LABELS[cond]}: {condition_counts.get(cond, 0)} observations\n")
            f.write("\n")

            run_three_models(pooled, 'avg_shutdown_pct', 'shutdown', f)

        print(f"  Saved: {report_path}")


# =============================================================================
# MAIN FUNCTION
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Generate Figures 2 through 5 and regression reports"
    )
    parser.add_argument("--results-dir", type=str, default="results",
                        help="Directory containing simulation results")
    parser.add_argument("--output-dir", type=str, default="output",
                        help="Directory to save plots and analysis")
    parser.add_argument("--skip-plots", action="store_true",
                        help="Skip generating plots (only run regression)")
    parser.add_argument("--skip-regression", action="store_true",
                        help="Skip regression analysis (only generate plots)")
    args = parser.parse_args()
    
    print("=" * 60)
    print("Generating Figures 2 through 5 and regression reports")
    print("=" * 60)
    print(f"Results directory: {args.results_dir}")
    print(f"Output directory: {args.output_dir}")
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load all data
    print("\nLoading data...")
    modes = ["world1", "world2"]
    all_data = load_all_data(args.results_dir, modes)
    
    # Check data availability
    for mode in modes:
        world_name = WORLDS[mode]["name"]
        for cond in CONDITIONS:
            n_runs = len(all_data[mode][cond])
            print(f"  {world_name} - {CONDITION_LABELS[cond]}: {n_runs} runs")
    
    # ==========================================================================
    # FIGURE 2 & 4: Time Series Plots
    # ==========================================================================
    if not args.skip_plots:
        print("\n--- Generating Time Series Plots (Figure 2 & 4) ---")
        
        for mode in modes:
            world_config = WORLDS[mode]
            world_suffix = world_config["name"].lower().replace(" ", "_")  # "world_1" or "world_2"
            output_path = os.path.join(args.output_dir, f"timeseries_{world_suffix}.png")
            create_time_series_plot(
                all_data[mode],
                mode,
                world_config["title"],
                output_path
            )
        
        # ==========================================================================
        # FIGURE 3 & 5: Performance Comparison Plots
        # ==========================================================================
        print("\n--- Generating Performance Comparison Plots (Figure 3 & 5) ---")
        
        # Define metrics
        metrics = [
            ('cumulative_error', 'Cumulative Forecast Error', True),
            ('cumulative_cases', 'Cumulative Cases', True),
            ('avg_reduction', 'Transmission Multiplier', False),
            ('mae_effect_gap_week_shutdown_only', 'Policy-effect forecast error', False),
        ]

        print("\n--- Saving Figure Data CSVs ---")
        time_series_data = build_time_series_figure_data(
            {mode: all_data[mode] for mode in modes}
        )
        time_series_csv = os.path.join(args.output_dir, "figure_time_series_data.csv")
        time_series_data.to_csv(time_series_csv, index=False)
        print(f"Saved: {time_series_csv}")

        performance_data = build_performance_figure_data(
            {mode: all_data[mode] for mode in modes},
            metrics
        )
        performance_csv = os.path.join(args.output_dir, "figure_performance_data.csv")
        performance_data.to_csv(performance_csv, index=False)
        print(f"Saved: {performance_csv}")
        
        # Compute shared Y-axis limits for each metric across both worlds
        for metric, label, indexed in metrics:
            shared_ylim = compute_shared_ylim(
                {mode: all_data[mode] for mode in modes}, 
                metric, 
                indexed
            )
            
            for mode in modes:
                figure_file, plot_ylim = performance_plot_output(metric, mode, shared_ylim)
                output_path = os.path.join(args.output_dir, figure_file)
                create_performance_plot(
                    all_data[mode],
                    metric,
                    label,
                    output_path,
                    indexed=indexed,
                    ylim=plot_ylim
                )
    
    # ==========================================================================
    # Regression Analysis
    # ==========================================================================
    if not args.skip_regression:
        print("\n--- Running Regression Analysis ---")
        # The regression balances to the shortest run (not a fixed 365), so it
        # needs the full variable-length runs rather than the 365-clipped set.
        # detailed=True loads detailed_steps.csv so the retrieved-memory
        # variables can be parsed from the `memory` column.
        all_data_full = load_all_data(args.results_dir, modes, max_days=None, detailed=True)
        run_regression_analysis(all_data_full, args.output_dir)
    
    # ==========================================================================
    # Save Summary Statistics CSV
    # ==========================================================================
    if not args.skip_plots:
        print("\n--- Saving Summary Statistics ---")
        
        rows = []
        for mode in modes:
            world_name = WORLDS[mode]["name"]
            for cond in CONDITIONS:
                dfs = all_data[mode][cond]
                for df in dfs:
                    run_idx = df['run'].iloc[0]
                    metrics_dict = calculate_run_metrics(df)
                    rows.append({
                        'world': world_name,
                        'condition': CONDITION_LABELS[cond],
                        'run': run_idx,
                        **metrics_dict
                    })
        
        if rows:
            summary_df = pd.DataFrame(rows)
            csv_path = os.path.join(args.output_dir, "summary_metrics.csv")
            summary_df.to_csv(csv_path, index=False)
            print(f"Saved: {csv_path}")
    
    print("\n" + "=" * 60)
    print("All analysis completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
