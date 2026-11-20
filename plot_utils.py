"""Plotting utilities for simulation visualization"""
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np


def _set_time_axis_ticks(ax, max_steps: int):
    """Set detailed x-axis ticks for time steps"""
    if max_steps <= 50:
        major_ticks = np.arange(0, max_steps + 1, 5)
        minor_ticks = np.arange(0, max_steps + 1, 1)
    elif max_steps <= 200:
        major_ticks = np.arange(0, max_steps + 1, 20)
        minor_ticks = np.arange(0, max_steps + 1, 5)
    elif max_steps <= 500:
        major_ticks = np.arange(0, max_steps + 1, 50)
        minor_ticks = np.arange(0, max_steps + 1, 10)
    else:
        major_ticks = np.arange(0, max_steps + 1, 100)
        minor_ticks = np.arange(0, max_steps + 1, 25)

    ax.set_xticks(major_ticks)
    ax.set_xticks(minor_ticks, minor=True)
    ax.grid(True, which='major', alpha=0.3)
    ax.grid(True, which='minor', alpha=0.1)


def plot_outcome_forecast_decision(ax, df, step_col='day',
                                   outcome_col='actual_outcome',
                                   no_policy_outcome_col='actual_without_policy',
                                   decision_col='avg_shutdown_pct',
                                   title_prefix='Outcome & Decision Over Time',
                                   show_decision_lines=True,
                                   llm_prediction_col='llm_prediction_with_policy',
                                   llm_prediction_without_col='llm_prediction_without_policy'):
    """
    Create outcome/prediction/decision combined plot with twin axes.

    Visualizes:
    - Actual outcome (blue line)
    - LLM prediction with policy (green squares) - on decision days
    - LLM prediction without policy (red triangles) - on decision days
    - Shutdown percentage (green/orange fill)

    Args:
        ax: matplotlib axes object
        df: DataFrame with simulation results
        step_col: column name for x-axis (default: 'day')
        outcome_col: column name for actual outcome
        no_policy_outcome_col: column name for no-policy counterfactual outcome
        decision_col: column name for shutdown percentage (0.0-1.0)
        title_prefix: title text
        show_decision_lines: if True, show vertical lines at decision days
        llm_prediction_col: column name for LLM predictions with policy
        llm_prediction_without_col: column name for LLM predictions without policy

    Returns:
        ax, ax_twin: both axes objects
    """
    total_infected = df[outcome_col].sum()

    # Add vertical lines at decision days
    if show_decision_lines and 'is_decision_day' in df.columns:
        decision_days = df[df['is_decision_day'] == True][step_col]
        for decision_day in decision_days:
            ax.axvline(x=decision_day, color='gray', linestyle='--',
                       linewidth=0.8, alpha=0.4, zorder=1)

    # Plot actual outcome
    ax.plot(df[step_col], df[outcome_col],
            color='blue', linewidth=2, label='Actual Outcome', alpha=0.8)

    if no_policy_outcome_col in df.columns:
        ax.plot(df[step_col], df[no_policy_outcome_col],
                color='red', linewidth=2, linestyle='--',
                label='Actual Without Policy', alpha=0.7)

    # Plot LLM predictions on decision days
    if 'is_decision_day' in df.columns:
        decision_days_df = df[df['is_decision_day'] == True].copy()

        # Prediction with policy (green squares)
        if llm_prediction_col in df.columns:
            with_policy_df = decision_days_df[decision_days_df[llm_prediction_col].notna()]
            if len(with_policy_df) > 0:
                ax.scatter(with_policy_df[step_col], with_policy_df[llm_prediction_col],
                           color='green', s=50, marker='s', linewidths=1,
                           label='Prediction (with policy)', zorder=6, alpha=0.9,
                           edgecolors='darkgreen')

        # Prediction without policy (red triangles)
        if llm_prediction_without_col in df.columns:
            without_policy_df = decision_days_df[decision_days_df[llm_prediction_without_col].notna()]
            if len(without_policy_df) > 0:
                ax.scatter(without_policy_df[step_col], without_policy_df[llm_prediction_without_col],
                           color='orange', s=50, marker='^', linewidths=1,
                           label='Prediction (without policy)', zorder=5, alpha=0.9,
                           edgecolors='darkred')

    # Create twin axis for shutdown level
    ax_twin = ax.twinx()
    open_rate = 1 - df[decision_col]
    ax_twin.fill_between(df[step_col], 0, open_rate,
                         color='green', alpha=0.2, label='OPEN')
    ax_twin.fill_between(df[step_col], open_rate, 1,
                         color='orange', alpha=0.2, label='SHUTDOWN')
    ax_twin.set_ylim(0, 1)
    ax_twin.set_ylabel('Shutdown Level', fontsize=12)
    ax_twin.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax_twin.set_yticklabels(['0%', '25%', '50%', '75%', '100%'])

    # Labels and title
    ax.set_xlabel('Day', fontsize=12)
    ax.set_ylabel('Cases', fontsize=12)
    ax.set_title(f'{title_prefix} (Total: {total_infected:.0f})',
                 fontsize=14, fontweight='bold')

    # Combine legends
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax_twin.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc='best', fontsize=8)

    # Set time axis ticks
    max_steps = df[step_col].max()
    _set_time_axis_ticks(ax, max_steps)

    return ax, ax_twin


def save_outcome_forecast_decision_plot(df, output_path, **kwargs):
    """
    Create and save standalone outcome/prediction/decision plot.

    Args:
        df: DataFrame with simulation results
        output_path: path to save PNG file
        **kwargs: passed to plot_outcome_forecast_decision()
    """
    fig, ax = plt.subplots(figsize=(12, 8))
    plot_outcome_forecast_decision(ax, df, **kwargs)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved plot to {output_path}")


def plot_prediction_comparison(ax, df, step_col='day',
                               outcome_col='actual_outcome',
                               prediction_col='llm_prediction'):
    """
    Create scatter plot comparing actual vs predicted cases.

    Args:
        ax: matplotlib axes object
        df: DataFrame with simulation results
        step_col: column for time (used for coloring)
        outcome_col: column for actual outcome
        prediction_col: column for LLM prediction

    Returns:
        ax: axes object
    """
    # Filter decision days with predictions
    decision_data = df[df['is_decision_day'] == True].copy()
    decision_data = decision_data.dropna(subset=[prediction_col, outcome_col])

    if len(decision_data) == 0:
        ax.text(0.5, 0.5, 'No prediction data', ha='center', va='center',
                transform=ax.transAxes, fontsize=12)
        return ax

    actual = decision_data[outcome_col].values
    predicted = decision_data[prediction_col].values
    days = decision_data[step_col].values

    # Scatter with time coloring
    scatter = ax.scatter(actual, predicted, c=days, cmap='viridis',
                         alpha=0.7, s=60, edgecolors='white', linewidths=0.5)
    plt.colorbar(scatter, ax=ax, label='Day')

    # Perfect prediction line
    max_val = max(actual.max(), predicted.max()) * 1.1
    min_val = min(actual.min(), predicted.min()) * 0.9 if min(actual.min(), predicted.min()) > 0 else 0
    ax.plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.5,
            label='Perfect prediction', linewidth=2)

    # Metrics
    mae = np.mean(np.abs(actual - predicted))
    correlation = np.corrcoef(actual, predicted)[0, 1] if len(actual) > 1 else 0

    ax.set_title(f'Actual vs Predicted (MAE={mae:.1f}, r={correlation:.3f})',
                 fontsize=12, fontweight='bold')
    ax.set_xlabel('Actual Cases', fontsize=11)
    ax.set_ylabel('Predicted Cases', fontsize=11)
    ax.set_xlim(min_val, max_val)
    ax.set_ylim(min_val, max_val)
    ax.set_aspect('equal')
    ax.grid(alpha=0.3)
    ax.legend(loc='upper left', fontsize=9)

    return ax


def save_prediction_comparison_plot(df, output_path, **kwargs):
    """
    Create and save prediction comparison scatter plot.

    Args:
        df: DataFrame with simulation results
        output_path: path to save PNG file
        **kwargs: passed to plot_prediction_comparison()
    """
    fig, ax = plt.subplots(figsize=(8, 8))
    plot_prediction_comparison(ax, df, **kwargs)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved plot to {output_path}")
