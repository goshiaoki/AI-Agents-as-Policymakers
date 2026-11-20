"""
Agent with Memory

This module implements a decision-making agent for epidemic management simulation.
The agent has:
- Episodic memory of past decisions and outcomes
- LLM-based decision making with optional parallel inference

The agent receives epidemic forecasts and makes weekly shutdown decisions (0-100%).
Multiple LLM inferences can be averaged to reduce variance.
"""

from typing import List, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

from memory import MemoryStore
from llm_interface import Decision


def aggregate_values(values: List[float], method: str = "mean") -> float:
    """Aggregate ensemble member values by the chosen method.

    - "mean":    arithmetic mean (default)
    - "median":  median
    - "trimmed": trimmed mean — drop the single lowest and highest value
                 (e.g. 10 members -> middle 8), then average. Falls back to the
                 mean when there are 2 or fewer values to trim.
    """
    arr = np.asarray(values, dtype=float)
    if method == "median":
        return float(np.median(arr))
    if method == "trimmed":
        if arr.size > 2:
            arr = np.sort(arr)[1:-1]
        return float(np.mean(arr))
    if method == "mean":
        return float(np.mean(arr))
    raise ValueError(f"Invalid aggregation method: {method}")


class Agent:
    """
    Decision-making agent with memory.

    The agent uses an LLM to decide on shutdown levels based on:
    - Current epidemic forecast
    - Past memories (decisions and outcomes)
    """

    def __init__(self, agent_id: int, memory_count: int = 10,
                 memory_strategy: str = "recency"):
        """
        Initialize an agent.

        Args:
            agent_id: Unique identifier for the agent
            memory_count: Number of memories to retrieve for decisions
            memory_strategy: Memory retrieval scheme ("recency", "error", "impact")
        """
        self.id = agent_id
        self.memory = MemoryStore(strategy=memory_strategy)
        self.memory_count = memory_count

    def decide(self, llm, week: int,
               lastweek_actual: float = None, lastweek_shutdown_pct: float = None,
               add_knowledge: bool = False, behavior_mode: str = "world2",
               num_llm: int = 1, aggregation: str = "mean",
               knowledge_type: str = "standard",
               prompt_variant: str = "original") -> Tuple[Decision, List[Decision], str]:
        """
        Make a shutdown decision using LLM.

        Args:
            llm: LLM interface (LLMInterface or MockLLM)
            week: Current week number
            lastweek_actual: Last week's actual cases
            lastweek_shutdown_pct: Last week's shutdown percentage (0-100)
            add_knowledge: Add epidemic dynamics knowledge to prompt
            behavior_mode: Behavior mode for knowledge prompt
            num_llm: Number of LLM inferences to aggregate
            aggregation: How to combine ensemble members ("mean", "median", "trimmed")

        Returns:
            Tuple of (aggregated_decision, list_of_individual_decisions, memory_prompt)
        """
        # Retrieve memories for context
        retrieved_memories = self.memory.retrieve(self.memory_count)
        memory_prompt = self._format_memories(retrieved_memories, prompt_variant)

        # LLM call function
        def make_llm_call():
            return llm.get_decision(
                memory=memory_prompt,
                week=week,
                lastweek_actual=lastweek_actual,
                lastweek_shutdown_pct=lastweek_shutdown_pct,
                add_knowledge=add_knowledge,
                behavior_mode=behavior_mode,
                knowledge_type=knowledge_type,
                prompt_variant=prompt_variant
            )

        # Single inference - no threading overhead
        if num_llm == 1:
            decision = make_llm_call()
            return decision, [decision], memory_prompt

        # Multiple inferences in parallel
        individual_decisions = []
        with ThreadPoolExecutor(max_workers=num_llm) as executor:
            futures = [executor.submit(make_llm_call) for _ in range(num_llm)]
            for future in as_completed(futures):
                individual_decisions.append(future.result())

        # Aggregate numeric results by the chosen method (mean/median/trimmed),
        # applied independently to each quantity.
        agg_shutdown = aggregate_values(
            [d.shutdown_percentage for d in individual_decisions], aggregation)
        agg_pred_with = aggregate_values(
            [d.prediction_with_new_policy for d in individual_decisions], aggregation)
        agg_pred_without = aggregate_values(
            [d.prediction_without_policy for d in individual_decisions], aggregation)

        aggregated_decision = Decision(
            shutdown_percentage=agg_shutdown,
            reasoning=individual_decisions[0].reasoning,
            prediction_without_policy=int(agg_pred_without),
            prediction_with_new_policy=int(agg_pred_with),
            prompt_used=individual_decisions[0].prompt_used
        )

        return aggregated_decision, individual_decisions, memory_prompt

    def _format_memories(self, memories, prompt_variant: str = "original") -> str:
        """Format memories as prompt string (Japanese for the japanese variant)."""
        if prompt_variant == "japanese":
            if not memories:
                return "まだ過去の記憶はありません。"
            lines = ["特に、以下の出来事を覚えています："]
            for m in memories:
                lines.append(
                    f"- 第{m.week}週、感染者数は{m.actual_outcome:.0f}人で、"
                    f"あなたの封鎖レベルは{m.shutdown_percentage * 100:.0f}%でした。"
                )
            return "\n".join(lines)

        if not memories:
            return "You have no past memories yet."

        lines = ["You particularly remember the following incidents:"]
        for m in memories:
            lines.append(f"- {m.to_string()}")
        return "\n".join(lines)

    def record(self, week: int, shutdown_percentage: float, actual_outcome: float,
               predicted_cases: float = None):
        """
        Record decision outcome and update memory.

        Args:
            week: Week number
            shutdown_percentage: Chosen shutdown level (0.0-1.0)
            actual_outcome: Actual reported cases
            predicted_cases: LLM's forecast for that week (used by "error" weighting)
        """
        self.memory.add(week, shutdown_percentage, actual_outcome,
                        predicted_cases=predicted_cases)
