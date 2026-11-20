"""
Memory System with Weighted Retrieval

This module implements an episodic memory system for agents. Memories store
past decisions and outcomes. Retrieval uses weighted random sampling; the
weighting scheme is selectable:

    - "recency" (default): more recent memories are more likely to be retrieved.
          weight_i = exp((index_i - n) * 0.1), normalized
    - "error":   memories whose forecast was most wrong are prioritized.
          weight_i = |predicted_cases_i - actual_cases_i|, normalized
    - "impact":  high-caseload (most consequential) weeks are prioritized.
          weight_i = actual_cases_i (reported cases), normalized

All schemes fall back to uniform weights when their raw weights sum to zero
(e.g. an "error" scheme before any forecasts exist), and a tiny floor keeps
every memory sampleable under without-replacement sampling.
"""

import numpy as np
from dataclasses import dataclass
from typing import List, Optional


# Selectable retrieval strategies. "recency" preserves the original behavior.
VALID_STRATEGIES = ("recency", "error", "impact")


@dataclass
class MemoryEntry:
    """A single memory entry storing a past decision and its outcome."""
    week: int
    shutdown_percentage: float  # Agent's decision (0.0-1.0)
    actual_outcome: float       # Actual reported cases
    predicted_cases: Optional[float] = None  # LLM's forecast for that week (for "error" weighting)

    def to_string(self) -> str:
        """Format memory as human-readable string for LLM prompt."""
        shutdown_pct = self.shutdown_percentage * 100
        return (
            f"On Week {self.week}, the number of cases was {self.actual_outcome:.0f} "
            f"and your shutdown level was {shutdown_pct:.0f}%."
        )


class MemoryStore:
    """
    Episodic memory store with weighted retrieval.

    Memories are retrieved using weighted random sampling. The weighting scheme
    is chosen at construction (see module docstring): "recency" (default),
    "error", or "impact".
    """

    def __init__(self, strategy: str = "recency"):
        if strategy not in VALID_STRATEGIES:
            raise ValueError(
                f"Invalid memory strategy: {strategy!r}. "
                f"Choose one of {VALID_STRATEGIES}."
            )
        self.strategy = strategy
        self.memories: List[MemoryEntry] = []
        self._weights_cache = None

    def add(self, week: int, shutdown_percentage: float, actual_outcome: float,
            predicted_cases: Optional[float] = None):
        """Add a new memory entry.

        Args:
            week: Week number.
            shutdown_percentage: Chosen shutdown level (0.0-1.0).
            actual_outcome: Realized reported cases for that week.
            predicted_cases: LLM's forecast of cases for that week (only used by
                the "error" weighting scheme). None means "no forecast", which
                contributes zero error weight.
        """
        self.memories.append(
            MemoryEntry(week, shutdown_percentage, actual_outcome, predicted_cases)
        )
        self._weights_cache = None  # Invalidate cache

    def _raw_weights(self) -> np.ndarray:
        """Unnormalized, non-negative weights for the active strategy."""
        n = len(self.memories)

        if self.strategy == "recency":
            # Exponential recency decay from oldest to newest.
            indices = np.arange(n)
            return np.exp((indices - n) * 0.1)

        if self.strategy == "error":
            # |predicted - actual|; a missing forecast contributes zero error.
            return np.array([
                abs(m.predicted_cases - m.actual_outcome)
                if m.predicted_cases is not None else 0.0
                for m in self.memories
            ], dtype=float)

        if self.strategy == "impact":
            # Reported cases (consequential weeks weigh more).
            return np.array([max(m.actual_outcome, 0.0) for m in self.memories],
                            dtype=float)

        raise ValueError(f"Invalid memory strategy: {self.strategy!r}")

    def calculate_weights(self) -> np.ndarray:
        """
        Calculate normalized retrieval weights for the active strategy.

        Returns:
            Normalized weight array for all memories.
        """
        if self._weights_cache is not None:
            return self._weights_cache

        if not self.memories:
            return np.array([])

        raw = np.maximum(self._raw_weights(), 0.0)

        # Fall back to uniform when the scheme has nothing to go on yet.
        if raw.sum() <= 0:
            raw = np.ones(len(self.memories))

        # Tiny uniform floor so every memory stays sampleable under
        # without-replacement sampling (avoids "fewer non-zero entries than
        # size" when many weights are exactly zero).
        raw = raw + 1e-12 * raw.max()

        weights = raw / raw.sum()
        self._weights_cache = weights
        return self._weights_cache

    def retrieve(self, count: int = 5) -> List[MemoryEntry]:
        """
        Retrieve memories using weighted random sampling.

        Args:
            count: Number of memories to retrieve.

        Returns:
            List of retrieved MemoryEntry objects, sorted by week.
        """
        if not self.memories:
            return []

        count = min(count, len(self.memories))
        if count == len(self.memories):
            return self.memories.copy()

        weights = self.calculate_weights()
        indices = np.random.choice(
            len(self.memories), size=count, replace=False, p=weights
        )
        sorted_indices = sorted(indices)
        return [self.memories[i] for i in sorted_indices]
