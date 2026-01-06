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
from typing import Dict, List
from datetime import datetime
from tqdm import tqdm
from scipy.integrate import odeint

from agent import Agent
from llm_interface import LLMInterface, MockLLM, Decision


# Constants
DECISION_INTERVAL = 7  # Agent makes decisions every N days
GOV_SHUTDOWN_EFFECT = 0.8  # Full shutdown reduces transmission by this factor
NOISE_RANGE = (0.5, 1.5)  # Stochastic noise bounds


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
                 I0: float = 1.0, E0: float = 0.0,
                 human_behavior_k: float = 0.0005,
                 behavior_mode: str = "world2"):
        self.N = N
        self.beta = beta
        self.latent_period = latent_period
        self.infectious_period = infectious_period
        self.S = N - I0 - E0
        self.E = E0
        self.I = I0
        self.R = 0.0
        self.human_behavior_k = human_behavior_k
        self.behavior_mode = behavior_mode
        self.history: List[Dict] = []

    def _calculate_behavior(self, shutdown_percentage: float, last_week_cases: float) -> float:
        """Calculate behavioral modification factor based on mode."""
        gov = 1.0 - GOV_SHUTDOWN_EFFECT * shutdown_percentage
        human = 1.0 / (1.0 + self.human_behavior_k * last_week_cases)

        if self.behavior_mode == "world2":
            return gov * human
        elif self.behavior_mode == "world1":
            return gov
        else:
            raise ValueError(f"Invalid behavior_mode: {self.behavior_mode}")

    def step(self, shutdown_percentage: float = 0.5, dt: float = 1.0,
             last_week_cases: float = 0.0) -> float:
        """
        Advance epidemic by one time step.

        Args:
            shutdown_percentage: Government shutdown level (0.0-1.0)
            dt: Time step size
            last_week_cases: Last week's cases (for human behavior)

        Returns:
            Reported infections (people becoming infectious)
        """
        noise = np.random.uniform(*NOISE_RANGE)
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

        # Integrate
        sol = odeint(deriv, [self.S, self.E, self.I, self.R], [0, dt])
        self.S = max(0, sol[-1, 0])
        self.E = max(0, sol[-1, 1])
        self.I = max(0, sol[-1, 2])
        self.R = max(0, sol[-1, 3])

        # Report: people becoming infectious
        reported_i = self.E / self.latent_period

        self.history.append({
            'S': self.S, 'E': self.E, 'I': self.I, 'R': self.R,
            'reported_i': reported_i, 'beta_eff': beta_eff
        })
        return reported_i


class Simulation:
    """
    Main simulation orchestration class.

    Runs daily epidemic updates with weekly agent decision-making.
    """

    def __init__(self, num_steps: int = 365,
                 memory_count: int = 5, use_mock: bool = True,
                 api_key: str = None,
                 population_size: float = 1e6,
                 random_seed: int = None,
                 behavior_mode: str = "world2",
                 decision_start_week: int = 1, human_behavior_k: float = 0.0005,
                 add_knowledge: bool = False, num_llm: int = 1,
                 temperature: float = 1.0):
        """
        Initialize simulation.

        Args:
            num_steps: Number of days to simulate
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
            temperature: LLM temperature (0.0-2.0)
        """
        # Set seeds
        if random_seed is not None:
            np.random.seed(random_seed)
            random.seed(random_seed)

        self.num_steps = num_steps
        self.random_seed = random_seed
        self.memory_count = memory_count
        self.decision_start_week = decision_start_week
        self.population_size = population_size
        self.use_mock = use_mock
        self.behavior_mode = behavior_mode
        self.add_knowledge = add_knowledge
        self.num_llm = num_llm
        self.temperature = temperature
        self.results: List[Dict] = []

        # Create agent
        self.agent = Agent(agent_id=0, memory_count=memory_count)

        # Create SEIR model
        self.seir_model = SEIRModel(
            N=population_size,
            behavior_mode=behavior_mode,
            human_behavior_k=human_behavior_k
        )

        # Create LLM
        if not use_mock:
            self.llm = LLMInterface(api_key, population_size=population_size, temperature=temperature)
        else:
            self.llm = MockLLM()

    def run(self, verbose: bool = True) -> pd.DataFrame:
        """
        Run the full simulation.

        Args:
            verbose: Show progress bar

        Returns:
            DataFrame with daily results
        """
        iterator = tqdm(range(1, self.num_steps + 1)) if verbose else range(1, self.num_steps + 1)

        lastweek_actual = None
        lastweek_shutdown_pct = None
        current_decision = None
        current_memory = None
        daily_outcomes = []

        for day in iterator:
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
                        num_llm=self.num_llm
                    )
                    llm_prediction_with = decision.prediction_with_new_policy
                    llm_prediction_without = decision.prediction_without_policy

                current_decision = decision
                lastweek_shutdown_pct = decision.shutdown_percentage * 100

            # Generate outcome
            actual_outcome = self.seir_model.step(
                current_decision.shutdown_percentage,
                last_week_cases=lastweek_actual if lastweek_actual is not None else 0.0
            )
            daily_outcomes.append(actual_outcome)

            # Record agent memory on decision days
            if is_decision_day:
                self.agent.record(
                    week_number, current_decision.shutdown_percentage, actual_outcome
                )

            # Store results
            self.results.append({
                'day': day,
                'is_decision_day': is_decision_day,
                'llm_prediction_with_policy': llm_prediction_with,
                'llm_prediction_without_policy': llm_prediction_without,
                'actual_outcome': actual_outcome,
                'avg_shutdown_pct': current_decision.shutdown_percentage,
                'beta_eff': self.seir_model.history[-1]['beta_eff'],
                'reasoning': current_decision.reasoning if is_decision_day else None,
                'memory': current_memory if is_decision_day else None,
                'prompt_used': current_decision.prompt_used if is_decision_day else None
            })

        return pd.DataFrame(self.results)

    def save(self, folder_name: str = "results", plot: bool = True):
        """Save simulation results to folder.

        Args:
            folder_name: Output folder path
            plot: Generate visualization plots (default: True)
        """
        os.makedirs(folder_name, exist_ok=True)

        # Save steps.csv (main output used in analysis - no reasoning/memory)
        df = pd.DataFrame(self.results)
        df_steps = df[['day', 'is_decision_day', 'llm_prediction_with_policy', 'llm_prediction_without_policy', 'actual_outcome', 'avg_shutdown_pct', 'beta_eff']]
        df_steps.to_csv(f"{folder_name}/steps.csv", index=False)

        # Save detailed_steps.csv (all columns including reasoning and memory)
        df_detailed = df.copy()
        df_detailed['memory'] = df_detailed['memory'].apply(lambda x: x.replace('\n', ' | ') if x else x)
        df_detailed['reasoning'] = df_detailed['reasoning'].apply(lambda x: x.replace('\n', ' | ') if x else x)
        df_detailed.to_csv(f"{folder_name}/detailed_steps.csv", index=False)

        # Calculate summary statistics
        total_cases = df['actual_outcome'].sum()
        peak_cases = df['actual_outcome'].max()
        peak_day = int(df.loc[df['actual_outcome'].idxmax(), 'day'])
        avg_shutdown = df['avg_shutdown_pct'].mean()

        # Save settings
        settings = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "simulation_settings": {
                "num_steps": self.num_steps,
                "population_size": self.population_size,
                "use_mock_llm": self.use_mock,
                "memory_count": self.memory_count,
                "behavior_mode": self.behavior_mode,
                "decision_start_week": self.decision_start_week,
                "add_knowledge": self.add_knowledge,
                "num_llm": self.num_llm,
                "temperature": self.temperature,
                "random_seed": self.random_seed
            },
            "seir_params": {
                "beta": self.seir_model.beta,
                "latent_period": self.seir_model.latent_period,
                "infectious_period": self.seir_model.infectious_period,
                "N": self.seir_model.N,
                "I0": 1.0,
                "E0": 0.0,
                "R0": self.seir_model.beta * self.seir_model.infectious_period,
                "human_behavior_k": self.seir_model.human_behavior_k
            },
            "constants": {
                "decision_interval_days": DECISION_INTERVAL,
                "gov_shutdown_effect": GOV_SHUTDOWN_EFFECT,
                "noise_range": NOISE_RANGE
            },
            "summary": {
                "total_cases": total_cases,
                "peak_cases": peak_cases,
                "peak_day": peak_day,
                "avg_shutdown_pct": avg_shutdown,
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

        print(f"Saved results to {folder_name}/")

        # Generate plots
        if plot:
            from plot_utils import save_outcome_forecast_decision_plot
            save_outcome_forecast_decision_plot(df_steps, f"{folder_name}/outcome_decision.png")


if __name__ == "__main__":
    # Quick test
    sim = Simulation(num_steps=50, use_mock=True)
    results = sim.run()
    print(f"\nResults: {len(results)} days")
    print(f"Avg shutdown: {results['avg_shutdown_pct'].mean():.2%}")
    print(f"Final cases: {results['actual_outcome'].iloc[-1]:.0f}")
