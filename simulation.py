"""
SEIR Epidemic Simulation Engine

This module implements an SEIR (Susceptible-Exposed-Infectious-Recovered)
epidemic model with behavioral feedback. An agent makes weekly shutdown decisions
that affect disease transmission rates.

Key Components:
- SEIRModel: Core epidemic dynamics with behavioral modification
- Simulation: Main orchestration class

Behavioral Modes:
- "world1": Only government policy affects transmission (policy feedback)
- "world2": Government policy + voluntary human behavior affects transmission (policy + behavioral feedback)

SEIR Equations:
    dS/dt = -beta * behavior * S * I / N
    dE/dt = beta * behavior * S * I / N - E / latent_period
    dI/dt = E / latent_period - I / infectious_period
    dR/dt = I / infectious_period
"""

import os
import json
import numpy as np
import pandas as pd
import random
from typing import Dict, List, Optional
from datetime import datetime
from tqdm import tqdm
from scipy.integrate import odeint

from agent import Agent
from llm_interface import LLMInterface, MockLLM, Decision


# Constants
DECISION_INTERVAL = 7  # Agent makes decisions every N days
GOV_SHUTDOWN_EFFECT = 0.8  # Full shutdown reduces transmission by this factor
NOISE_RANGE = (0.5, 1.5)  # Stochastic noise bounds
DEFAULT_SIMULATION_DAYS = 365

# Extended runs can stop after this many consecutive weeks at or below the
# daily case threshold, once they have reached the requested minimum duration.
STOP_CASE_THRESHOLD = 100.0   # daily reported cases
STOP_CONSECUTIVE_WEEKS = 4    # weeks the threshold must hold to stop


class SEIRModel:
    """
    SEIR Epidemic Model with behavioral modification.

    Parameters:
        N: Total population size
        beta: Base transmission rate (R0 = beta * infectious_period)
        latent_period: Days in exposed state before becoming infectious
        infectious_period: Days infectious before recovery
        behavior_mode: How behavior affects transmission
        human_behavior_k: Sensitivity of human behavior to case counts
    """

    def __init__(self, N: float = 1e6, beta: float = 0.2,
                 latent_period: float = 4, infectious_period: float = 10,
                 I0: float = 100.0, E0: float = 40.0,
                 human_behavior_k: float = 0.0005,
                 gov_shutdown_effect: float = GOV_SHUTDOWN_EFFECT,
                 behavior_mode: str = "world2"):
        self.N = N
        self.beta = beta
        self.latent_period = latent_period
        self.infectious_period = infectious_period
        self.I0 = I0
        self.E0 = E0
        self.S = N - I0 - E0
        self.E = E0
        self.I = I0
        self.R = 0.0
        self.human_behavior_k = human_behavior_k
        # alpha: fraction by which a full shutdown reduces transmission.
        self.gov_shutdown_effect = gov_shutdown_effect
        self.behavior_mode = behavior_mode
        self.history: List[Dict] = []

    def _calculate_behavior(self, shutdown_percentage: float, last_week_cases: float) -> float:
        """Calculate behavioral modification factor based on mode."""
        gov = 1.0 - self.gov_shutdown_effect * shutdown_percentage
        human = 1.0 / (1.0 + self.human_behavior_k * last_week_cases)

        if self.behavior_mode == "world2":
            return gov * human
        elif self.behavior_mode == "world1":
            return gov
        else:
            raise ValueError(f"Invalid behavior_mode: {self.behavior_mode}")

    def _advance_state(self, state, shutdown_percentage: float, dt: float,
                       last_week_cases: float, noise: float) -> Dict:
        """Calculate the next SEIR state from a supplied state."""
        behavior = self._calculate_behavior(shutdown_percentage, last_week_cases)
        beta_eff = self.beta * behavior

        # SEIR differential equations
        def deriv(y, _t):
            S, E, I, R = y
            infection = beta_eff * S * I * noise / self.N
            becoming_infectious = E / self.latent_period
            recovery = I / self.infectious_period
            return [
                -infection,                           # dS/dt
                infection - becoming_infectious,      # dE/dt
                becoming_infectious - recovery,       # dI/dt
                recovery                              # dR/dt
            ]

        sol = odeint(deriv, state, [0, dt])
        next_state = {
            'S': max(0, sol[-1, 0]),
            'E': max(0, sol[-1, 1]),
            'I': max(0, sol[-1, 2]),
            'R': max(0, sol[-1, 3]),
            'beta_eff': beta_eff,
            'noise': noise
        }
        next_state['reported_i'] = next_state['E'] / self.latent_period
        return next_state

    def project_path(self, shutdown_percentage: float, n_days: int,
                     last_week_cases: float, noises, dt: float = 1.0) -> List[float]:
        """
        Project n_days of reported infections under a fixed policy WITHOUT
        mutating the model state.

        Used to estimate a policy's effect over a full decision horizon (e.g. a
        week) consistently with how the agent forecasts. The shutdown level and
        last_week_cases anchor are held fixed across the horizon, matching how
        the main loop applies one weekly decision for DECISION_INTERVAL days.

        Args:
            shutdown_percentage: Government shutdown level held over the horizon
            n_days: Number of days to project
            last_week_cases: Last week's cases anchor (for human behavior)
            noises: Sequence of length n_days of stochastic shocks (shared
                between paths so the difference isolates the policy effect)
            dt: Time step size

        Returns:
            List of daily reported infections over the horizon.
        """
        state = [self.S, self.E, self.I, self.R]
        reported = []
        for i in range(n_days):
            next_state = self._advance_state(
                state, shutdown_percentage, dt, last_week_cases, noises[i]
            )
            state = [next_state['S'], next_state['E'],
                     next_state['I'], next_state['R']]
            reported.append(next_state['reported_i'])
        return reported

    def preview_step(self, shutdown_percentage: float = 0.5, dt: float = 1.0,
                     last_week_cases: float = 0.0, noise: float = None) -> Dict:
        """
        Calculate one time step without mutating model state.

        Args:
            shutdown_percentage: Government shutdown level (0.0-1.0)
            dt: Time step size
            last_week_cases: Last week's cases (for human behavior)
            noise: Optional stochastic noise value. If None, sampled internally.

        Returns:
            Dict with next state, reported infections, beta_eff, and noise
        """
        if noise is None:
            noise = np.random.uniform(*NOISE_RANGE)

        return self._advance_state(
            [self.S, self.E, self.I, self.R],
            shutdown_percentage, dt, last_week_cases, noise
        )

    def step(self, shutdown_percentage: float = 0.5, dt: float = 1.0,
             last_week_cases: float = 0.0, noise: float = None) -> float:
        """
        Advance epidemic by one time step.

        Args:
            shutdown_percentage: Government shutdown level (0.0-1.0)
            dt: Time step size
            last_week_cases: Last week's cases (for human behavior)
            noise: Optional stochastic noise value. If None, sampled internally.

        Returns:
            Reported infections (people becoming infectious)
        """
        next_state = self.preview_step(
            shutdown_percentage=shutdown_percentage,
            dt=dt,
            last_week_cases=last_week_cases,
            noise=noise
        )

        self.S = next_state['S']
        self.E = next_state['E']
        self.I = next_state['I']
        self.R = next_state['R']

        self.history.append(next_state)
        return next_state['reported_i']


class Simulation:
    """
    Main simulation orchestration class.

    Runs daily epidemic updates with weekly agent decision-making.
    """

    def __init__(self, num_steps: int = DEFAULT_SIMULATION_DAYS,
                 memory_count: int = 5, use_mock: bool = True,
                 api_key: str = None,
                 population_size: float = 1e6,
                 random_seed: int = None,
                 behavior_mode: str = "world2",
                 decision_start_week: int = 1, human_behavior_k: float = 0.0005,
                 beta: float = 0.2, gov_shutdown_effect: float = GOV_SHUTDOWN_EFFECT,
                 add_knowledge: bool = False, num_llm: int = 1,
                 memory_strategy: str = "recency",
                 knowledge_type: str = "standard",
                 prompt_variant: str = "original",
                 temperature: float = 1.0,
                 reasoning_effort: str = None,
                 max_completion_tokens: int = None,
                 llm_cache_path: str = None,
                 provider: str = "openai",
                 model: str = None,
                 aggregation: str = "mean",
                 stop_case_threshold: float = STOP_CASE_THRESHOLD,
                 stop_consecutive_weeks: int = STOP_CONSECUTIVE_WEEKS,
                 max_steps: Optional[int] = None):
        """
        Initialize simulation.

        Args:
            num_steps: Number of days to simulate (default: 365). For extended
                runs, this is the minimum number of days.
            stop_case_threshold: Daily reported-case level the epidemic must stay
                at or below to count toward stopping (default: 100).
            stop_consecutive_weeks: Number of consecutive weeks the threshold must
                hold before the run stops (default: 4, i.e. a 28-day window).
            max_steps: Optional cap for an extended run. Defaults to num_steps.
            memory_count: Memory entries for agent
            use_mock: Use MockLLM instead of real API
            api_key: OpenAI API key (if not using mock)
            population_size: Total population
            random_seed: Seed for reproducibility
            behavior_mode: "world1" or "world2"
            decision_start_week: Week when agent starts making decisions
            human_behavior_k: Human behavior sensitivity coefficient
            add_knowledge: Add epidemic knowledge to prompts
            num_llm: Number of LLM inferences to average
            aggregation: Ensemble aggregation ("mean", "median", "trimmed")
            temperature: LLM temperature (0.0-2.0)
            reasoning_effort: Optional reasoning effort for reasoning models
                (e.g. "minimal" for faster calls). None keeps model default.
            max_completion_tokens: Optional cap on completion tokens. None = default.
            llm_cache_path: Optional SQLite cache for exact prompt responses.
        """
        # Set seeds
        if random_seed is not None:
            np.random.seed(random_seed)
            random.seed(random_seed)

        self.num_steps = num_steps
        self.stop_case_threshold = stop_case_threshold
        self.stop_consecutive_weeks = stop_consecutive_weeks
        self.max_steps = num_steps if max_steps is None else max(num_steps, max_steps)
        self.days_run = 0
        self.stop_reason = None
        self.random_seed = random_seed
        self.memory_count = memory_count
        self.decision_start_week = decision_start_week
        self.population_size = population_size
        self.use_mock = use_mock
        self.behavior_mode = behavior_mode
        self.add_knowledge = add_knowledge
        self.num_llm = num_llm
        self.memory_strategy = memory_strategy
        self.knowledge_type = knowledge_type
        self.prompt_variant = prompt_variant
        self.aggregation = aggregation
        self.temperature = temperature
        self.reasoning_effort = reasoning_effort
        self.max_completion_tokens = max_completion_tokens
        self.llm_cache_path = llm_cache_path
        self.provider = provider
        self.model = model
        self.results: List[Dict] = []

        # Create agent
        self.agent = Agent(agent_id=0, memory_count=memory_count,
                           memory_strategy=memory_strategy)

        # Create SEIR model
        self.seir_model = SEIRModel(
            N=population_size,
            beta=beta,
            gov_shutdown_effect=gov_shutdown_effect,
            behavior_mode=behavior_mode,
            human_behavior_k=human_behavior_k
        )

        # Create LLM
        if not use_mock:
            self.llm = LLMInterface(
                api_key, population_size=population_size, temperature=temperature,
                reasoning_effort=reasoning_effort,
                max_completion_tokens=max_completion_tokens,
                cache_path=llm_cache_path,
                provider=provider,
                model=model
            )
            # Record the model actually used (resolved provider default if None).
            self.model = self.llm.model
        else:
            self.llm = MockLLM()

    def run(self, verbose: bool = True) -> pd.DataFrame:
        """
        Run the full simulation.

        The run lasts ``num_steps`` days by default. With a higher ``max_steps``,
        it may continue until the cap or stop early if daily reported cases
        remain at or below ``stop_case_threshold`` for ``stop_consecutive_weeks``.

        Args:
            verbose: Show progress bar

        Returns:
            DataFrame with daily results
        """
        # Trailing window (in days) that must stay below threshold to stop.
        stop_window = self.stop_consecutive_weeks * DECISION_INTERVAL
        # Use an open-ended progress bar to cover both fixed and extended runs.
        pbar = tqdm(desc="Simulating", unit="day") if verbose else None

        lastweek_actual = None
        lastweek_shutdown_pct = None
        current_decision = None
        current_memory = None
        daily_outcomes = []
        stop_reason = "max_steps"

        day = 0
        while True:
            day += 1
            week_number = (day - 1) // DECISION_INTERVAL + 1
            is_decision_day = (day == 1) or ((day - 1) % DECISION_INTERVAL == 0)
            llm_prediction_with = None
            llm_prediction_without = None

            if is_decision_day:
                # Calculate last week's average
                if day > 1 and len(daily_outcomes) >= DECISION_INTERVAL:
                    lastweek_actual = np.mean(daily_outcomes[-DECISION_INTERVAL:])

                # Before decision start week: use default (0% shutdown)
                if week_number < self.decision_start_week:
                    decision = Decision(
                        shutdown_percentage=0.0,
                        reasoning=f"Default: No decision before Week {self.decision_start_week}",
                        prediction_without_policy=0,
                        prediction_with_new_policy=0
                    )
                    current_memory = None
                else:
                    # Agent decision-making
                    decision, _, current_memory = self.agent.decide(
                        self.llm, week_number,
                        lastweek_actual, lastweek_shutdown_pct,
                        add_knowledge=self.add_knowledge,
                        behavior_mode=self.behavior_mode,
                        num_llm=self.num_llm,
                        aggregation=self.aggregation,
                        knowledge_type=self.knowledge_type,
                        prompt_variant=self.prompt_variant
                    )
                    llm_prediction_with = decision.prediction_with_new_policy
                    llm_prediction_without = decision.prediction_without_policy

                current_decision = decision
                lastweek_shutdown_pct = decision.shutdown_percentage * 100

            # Weekly-horizon counterfactual: project the chosen policy and the
            # 0% baseline DECISION_INTERVAL days forward from the current state,
            # sharing a noise sequence from a dedicated RNG. The global RNG stream
            # is left untouched, so the realized trajectory (and every existing
            # column) is unchanged. This matches the agent's weekly forecast
            # horizon instead of a single day, removing the 1-day vs 1-week
            # mismatch in the policy-effect comparison.
            actual_with_policy_week = None
            actual_without_policy_week = None
            actual_effect_week = None
            effect_gap_week = None
            effect_gap_week_norm = None
            if (is_decision_day and llm_prediction_with is not None
                    and llm_prediction_without is not None):
                proj_seed = int(self.random_seed) if self.random_seed is not None else 0
                proj_rng = np.random.default_rng((proj_seed, day))
                proj_noises = proj_rng.uniform(*NOISE_RANGE, size=DECISION_INTERVAL)
                lw = lastweek_actual if lastweek_actual is not None else 0.0
                policy_path = self.seir_model.project_path(
                    current_decision.shutdown_percentage, DECISION_INTERVAL, lw, proj_noises)
                cf_path = self.seir_model.project_path(
                    0.0, DECISION_INTERVAL, lw, proj_noises)
                # Mean daily level over the week matches the per-day scale the
                # agent is anchored on (lastweek_actual is a 7-day daily mean).
                actual_with_policy_week = float(np.mean(policy_path))
                actual_without_policy_week = float(np.mean(cf_path))
                actual_effect_week = actual_without_policy_week - actual_with_policy_week
                effect_gap_week = (llm_prediction_without - llm_prediction_with) - actual_effect_week
                # Normalized error: forecast error as a fraction of the no-policy
                # case level, so it is scale-free and comparable across runs and
                # conditions. Guard against a near-zero baseline.
                if actual_without_policy_week > 1e-9:
                    effect_gap_week_norm = effect_gap_week / actual_without_policy_week

            # Advance the actual epidemic one day. The policy effect is measured
            # over the weekly horizon above (effect_gap_week), so no per-day
            # counterfactual is computed here.
            daily_noise = np.random.uniform(*NOISE_RANGE)
            actual_outcome = self.seir_model.step(
                current_decision.shutdown_percentage,
                last_week_cases=lastweek_actual if lastweek_actual is not None else 0.0,
                noise=daily_noise
            )
            predicted_effect = None
            if llm_prediction_without is not None and llm_prediction_with is not None:
                predicted_effect = llm_prediction_without - llm_prediction_with
            daily_outcomes.append(actual_outcome)

            # Record agent memory on decision days. The forecast under the chosen
            # policy is stored too, so the "error" retrieval scheme can weight a
            # memory by |predicted - actual|.
            if is_decision_day:
                self.agent.record(
                    week_number, current_decision.shutdown_percentage, actual_outcome,
                    predicted_cases=current_decision.prediction_with_new_policy
                )

            # Store results
            self.results.append({
                'day': day,
                'is_decision_day': is_decision_day,
                'llm_prediction_with_policy': llm_prediction_with,
                'llm_prediction_without_policy': llm_prediction_without,
                'actual_outcome': actual_outcome,
                'predicted_effect': predicted_effect,
                'actual_with_policy_week': actual_with_policy_week,
                'actual_without_policy_week': actual_without_policy_week,
                'actual_effect_week': actual_effect_week,
                'effect_gap_week': effect_gap_week,
                'effect_gap_week_norm': effect_gap_week_norm,
                'avg_shutdown_pct': current_decision.shutdown_percentage,
                'beta_eff': self.seir_model.history[-1]['beta_eff'],
                'reasoning': current_decision.reasoning if is_decision_day else None,
                'memory': current_memory if is_decision_day else None,
                'prompt_used': current_decision.prompt_used if is_decision_day else None
            })

            if pbar is not None:
                pbar.update(1)

            # Always stop at the cap. Extended runs may also stop after the
            # minimum duration if cases stay at or below the threshold.
            if day >= self.max_steps:
                break
            if (day >= self.num_steps and len(daily_outcomes) >= stop_window
                    and max(daily_outcomes[-stop_window:]) <= self.stop_case_threshold):
                stop_reason = "low_cases"
                break

        if pbar is not None:
            pbar.close()

        self.days_run = day
        self.stop_reason = stop_reason
        return pd.DataFrame(self.results)

    def save(self, folder_name: str = "results", plot: bool = True,
             detailed: bool = True, verbose: bool = True):
        """Save simulation results to folder.

        Args:
            folder_name: Output folder path
            plot: Generate visualization plots (default: True)
            detailed: Save detailed_steps.csv with prompts/reasoning (default: True)
            verbose: Print save status (default: True)
        """
        os.makedirs(folder_name, exist_ok=True)

        # Save steps.csv (main output used in analysis - no reasoning/memory)
        df = pd.DataFrame(self.results)
        df_steps = df[[
            'day', 'is_decision_day',
            'llm_prediction_with_policy', 'llm_prediction_without_policy',
            'actual_outcome', 'predicted_effect',
            'actual_with_policy_week', 'actual_without_policy_week',
            'actual_effect_week', 'effect_gap_week', 'effect_gap_week_norm',
            'avg_shutdown_pct', 'beta_eff'
        ]]
        df_steps.to_csv(f"{folder_name}/steps.csv", index=False)

        # Save detailed_steps.csv (all columns including reasoning and memory)
        if detailed:
            df_detailed = df.copy()
            df_detailed['memory'] = df_detailed['memory'].apply(lambda x: x.replace('\n', ' | ') if x else x)
            df_detailed['reasoning'] = df_detailed['reasoning'].apply(lambda x: x.replace('\n', ' | ') if x else x)
            df_detailed.to_csv(f"{folder_name}/detailed_steps.csv", index=False)

        # Calculate summary statistics
        total_cases = df['actual_outcome'].sum()
        peak_cases = df['actual_outcome'].max()
        peak_day = int(df.loc[df['actual_outcome'].idxmax(), 'day'])
        avg_shutdown = df['avg_shutdown_pct'].mean()
        mean_predicted_effect = df['predicted_effect'].dropna().mean()

        # Decompose the signed forecast error into bias (signed mean, where over-
        # and under-predictions cancel) and magnitude (MAE / RMSE, which do not).
        # Reporting all three avoids a model that is wrong in both directions
        # looking accurate via a near-zero signed mean. The policy effect is
        # measured over the weekly forecast horizon (actual_effect_week).
        def _error_stats(series):
            vals = series.dropna()
            if len(vals) == 0:
                return float('nan'), float('nan'), float('nan')
            bias = float(vals.mean())
            mae = float(vals.abs().mean())
            rmse = float(np.sqrt((vals ** 2).mean()))
            return bias, mae, rmse

        mean_actual_effect_week = df['actual_effect_week'].dropna().mean()
        # Non-normalized error (cases) and normalized error (fraction of the
        # no-policy case level), both decomposed into bias / MAE / RMSE.
        mean_effect_gap_week, mae_effect_gap_week, rmse_effect_gap_week = _error_stats(df['effect_gap_week'])
        mean_effect_gap_week_norm, mae_effect_gap_week_norm, rmse_effect_gap_week_norm = _error_stats(df['effect_gap_week_norm'])

        # Save settings
        settings = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "simulation_settings": {
                "num_steps": self.num_steps,
                "provider": self.provider,
                "model": self.model,
                "days_run": self.days_run,
                "stop_reason": self.stop_reason,
                "stop_case_threshold": self.stop_case_threshold,
                "stop_consecutive_weeks": self.stop_consecutive_weeks,
                "max_steps": self.max_steps,
                "population_size": self.population_size,
                "use_mock_llm": self.use_mock,
                "memory_count": self.memory_count,
                "behavior_mode": self.behavior_mode,
                "decision_start_week": self.decision_start_week,
                "add_knowledge": self.add_knowledge,
                "knowledge_type": self.knowledge_type,
                "prompt_variant": self.prompt_variant,
                "num_llm": self.num_llm,
                "memory_strategy": self.memory_strategy,
                "aggregation": self.aggregation,
                "temperature": self.temperature,
                "random_seed": self.random_seed,
                "reasoning_effort": self.reasoning_effort,
                "max_completion_tokens": self.max_completion_tokens,
                "llm_cache_path": self.llm_cache_path
            },
            "seir_params": {
                "beta": self.seir_model.beta,
                "latent_period": self.seir_model.latent_period,
                "infectious_period": self.seir_model.infectious_period,
                "N": self.seir_model.N,
                "I0": self.seir_model.I0,
                "E0": self.seir_model.E0,
                "R0": self.seir_model.beta * self.seir_model.infectious_period,
                "human_behavior_k": self.seir_model.human_behavior_k
            },
            "constants": {
                "decision_interval_days": DECISION_INTERVAL,
                "gov_shutdown_effect": self.seir_model.gov_shutdown_effect,
                "noise_range": NOISE_RANGE
            },
            "summary": {
                "total_cases": total_cases,
                "peak_cases": peak_cases,
                "peak_day": peak_day,
                "avg_shutdown_pct": avg_shutdown,
                "mean_predicted_effect": mean_predicted_effect,
                "mean_actual_effect_week": mean_actual_effect_week,
                "mean_effect_gap_week": mean_effect_gap_week,
                "mae_effect_gap_week": mae_effect_gap_week,
                "rmse_effect_gap_week": rmse_effect_gap_week,
                "mean_effect_gap_week_norm": mean_effect_gap_week_norm,
                "mae_effect_gap_week_norm": mae_effect_gap_week_norm,
                "rmse_effect_gap_week_norm": rmse_effect_gap_week_norm,
                "final_S": self.seir_model.S,
                "final_E": self.seir_model.E,
                "final_I": self.seir_model.I,
                "final_R": self.seir_model.R
            }
        }

        with open(f"{folder_name}/settings.json", 'w') as f:
            json.dump(settings, f, indent=2)

        # Save settings.txt (human-readable format)
        with open(f"{folder_name}/settings.txt", 'w') as f:
            f.write("=" * 50 + "\n")
            f.write("SEIR Epidemic Simulation Settings\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"Timestamp: {settings['timestamp']}\n\n")

            f.write("--- Simulation Settings ---\n")
            for key, value in settings['simulation_settings'].items():
                f.write(f"  {key}: {value}\n")

            f.write("\n--- SEIR Parameters ---\n")
            for key, value in settings['seir_params'].items():
                f.write(f"  {key}: {value}\n")

            f.write("\n--- Constants ---\n")
            for key, value in settings['constants'].items():
                f.write(f"  {key}: {value}\n")

            f.write("\n--- Summary Statistics ---\n")
            f.write(f"  Total cases: {settings['summary']['total_cases']:.0f}\n")
            f.write(f"  Peak cases: {settings['summary']['peak_cases']:.0f}\n")
            f.write(f"  Peak day: {settings['summary']['peak_day']}\n")
            f.write(f"  Avg shutdown %: {settings['summary']['avg_shutdown_pct']:.2%}\n")
            f.write(f"  Mean predicted effect: {settings['summary']['mean_predicted_effect']:.0f}\n")
            f.write(f"  Mean actual effect (weekly): {settings['summary']['mean_actual_effect_week']:.1f}\n")
            f.write(f"  Effect gap (weekly)            bias: {settings['summary']['mean_effect_gap_week']:.1f}  MAE: {settings['summary']['mae_effect_gap_week']:.1f}  RMSE: {settings['summary']['rmse_effect_gap_week']:.1f}\n")
            f.write(f"  Effect gap (weekly, normalized) bias: {settings['summary']['mean_effect_gap_week_norm']:.3f}  MAE: {settings['summary']['mae_effect_gap_week_norm']:.3f}  RMSE: {settings['summary']['rmse_effect_gap_week_norm']:.3f}\n")
            f.write(f"  Final S: {settings['summary']['final_S']:.0f}\n")
            f.write(f"  Final E: {settings['summary']['final_E']:.0f}\n")
            f.write(f"  Final I: {settings['summary']['final_I']:.0f}\n")
            f.write(f"  Final R: {settings['summary']['final_R']:.0f}\n")

            # Get the last prompt used (from final decision day)
            last_prompt = None
            for result in reversed(self.results):
                if result.get('prompt_used'):
                    last_prompt = result['prompt_used']
                    break

            if last_prompt:
                f.write("\n--- Actual Prompt to LLM (from first agent, final step) ---\n")
                f.write(last_prompt)
                f.write("\n")

            f.write("\n" + "=" * 50 + "\n")

        if verbose:
            print(f"Saved results to {folder_name}/")

        # Generate plots
        if plot:
            from plot_utils import save_outcome_forecast_decision_plot
            save_outcome_forecast_decision_plot(df_steps, f"{folder_name}/outcome_decision.png")


if __name__ == "__main__":
    sim = Simulation(num_steps=50, use_mock=True)
    results = sim.run()
    print(f"\nResults: {len(results)} days (stop_reason={sim.stop_reason})")
    print(f"Avg shutdown: {results['avg_shutdown_pct'].mean():.2%}")
    print(f"Final cases: {results['actual_outcome'].iloc[-1]:.0f}")
