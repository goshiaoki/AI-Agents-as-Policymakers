"""
Memory System with Weighted Retrieval

This module implements an episodic memory system for agents. Memories store
past decisions and outcomes. Retrieval uses weighted sampling based on
recency (more recent memories are more likely to be retrieved).

Memory weighting formula:
    weight = exp((index - n) * 0.1), normalized
"""

import numpy as np
from dataclasses import dataclass
from typing import List


@dataclass
class MemoryEntry:
    """A single memory entry storing a past decision and its outcome."""
    week: int
    shutdown_percentage: float  # Agent's decision (0.0-1.0)
    actual_outcome: float       # Actual reported cases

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

    Memories are retrieved using weighted random sampling that prioritizes
    recent memories (recency weighting).
    """

    def __init__(self):
        self.memories: List[MemoryEntry] = []
        self._weights_cache = None

    def add(self, week: int, shutdown_percentage: float, actual_outcome: float):
        """Add a new memory entry."""
        self.memories.append(
            MemoryEntry(week, shutdown_percentage, actual_outcome)
        )
        self._weights_cache = None  # Invalidate cache

    def calculate_weights(self) -> np.ndarray:
        """
        Calculate retrieval weights based on recency.

        Returns:
            Normalized weight array for all memories.
        """
        if self._weights_cache is not None:
            return self._weights_cache

        if not self.memories:
            return np.array([])

        n = len(self.memories)

        # Recency: exponential decay from oldest to newest
        indices = np.arange(n)
        recency = np.exp((indices - n) * 0.1)
        recency /= recency.sum()

        self._weights_cache = recency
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
