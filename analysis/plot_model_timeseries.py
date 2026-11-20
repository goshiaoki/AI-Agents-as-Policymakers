"""Load run data and compute daily averages for the Figure A3 panels."""

import os
import json
import math
from typing import List, Optional, Dict

import pandas as pd

if __package__:
    from .result_paths import resolve_results_dir
else:
    from result_paths import resolve_results_dir


BASE_BETA = 0.2
BASE = {"beta": 0.2, "alpha": 0.8, "k": 0.0005}
NUM_LLM = {"base": 1, "ensemble": 10}
DEFAULT_MODEL = {"openai": "gpt-5-nano", "anthropic": "claude-haiku-4-5-20251001",
                 "gemini": "gemini-2.5-flash"}
BEHAVIOR_ALIAS = {"gov_only": "world1", "both": "world2", "gov_human": "world2",
                  "world1": "world1", "world2": "world2"}
PROVIDER_NAME = {"openai": "OpenAI", "anthropic": "Claude", "gemini": "Gemini"}

WORLD_TITLES = {
    "world1": "World 1 (policy feedback)",
    "world2": "World 2 (policy feedback + behavioral adaptation)",
}
WORLD_SUFFIX = {"world1": "world_1", "world2": "world_2"}


def _is_baseline(sim, seir) -> bool:
    """Check the prompt and baseline settings shared by all Figure A3 scenarios."""
    if (sim.get("prompt_variant") or "original") != "original":
        return False
    if (sim.get("aggregation") or "mean") != "mean":
        return False
    if (sim.get("memory_strategy") or "recency") != "recency":
        return False
    beta = float(seir.get("beta", BASE["beta"]))
    k = float(seir.get("human_behavior_k", BASE["k"]))
    if not (math.isclose(beta, BASE["beta"]) and math.isclose(k, BASE["k"])):
        return False
    return True


def collect_models(results_dir, mode, agent, knowledge,
                   only_models=None, knowledge_type="standard") -> Dict[str, List[pd.DataFrame]]:
    """Return {(provider, model) label: [run DataFrames]} for one condition.

    knowledge: add_knowledge flag. knowledge_type: which framing to keep when
    add_knowledge is True ("standard"/"misinformation"/"linear"); ignored for the
    no-knowledge condition. only_models: optional iterable of model ids to keep.
    """
    results_dir = resolve_results_dir(results_dir)
    want_llm = NUM_LLM[agent]
    only = set(only_models) if only_models else None
    groups: Dict[str, List[pd.DataFrame]] = {}
    for d in sorted(os.listdir(results_dir)):
        steps_path = os.path.join(results_dir, d, "steps.csv")
        settings_path = os.path.join(results_dir, d, "settings.json")
        if not (os.path.isfile(steps_path) and os.path.isfile(settings_path)):
            continue
        try:
            s = json.load(open(settings_path))
        except Exception:
            continue
        sim = s.get("simulation_settings", {})
        seir = s.get("seir_params", {})
        const = s.get("constants", {})
        if BEHAVIOR_ALIAS.get(sim.get("behavior_mode"), sim.get("behavior_mode")) != mode:
            continue
        if int(sim.get("num_llm", 1)) != want_llm:
            continue
        if bool(sim.get("add_knowledge", False)) != knowledge:
            continue
        # Knowledge framing only matters for knowledge runs.
        if knowledge and (sim.get("knowledge_type") or "standard") != knowledge_type:
            continue
        if not math.isclose(float(const.get("gov_shutdown_effect", BASE["alpha"])), BASE["alpha"]):
            continue
        if not _is_baseline(sim, seir):
            continue
        provider = sim.get("provider") or "openai"
        model = sim.get("model") or DEFAULT_MODEL.get(provider, "unknown")
        if only is not None and model not in only:
            continue
        label = f"{PROVIDER_NAME.get(provider, provider)}: {model}"
        df = pd.read_csv(steps_path)
        df["run"] = d
        groups.setdefault(label, []).append(df)
    return groups


def day_aggregate(dfs, max_days: Optional[int]) -> pd.DataFrame:
    combined = pd.concat(dfs, ignore_index=True)
    if max_days is not None:
        combined = combined[combined["day"] <= max_days]
    combined["reduction"] = combined["beta_eff"] / BASE_BETA
    return combined.groupby("day").agg(
        actual_outcome=("actual_outcome", "mean"),
        reduction=("reduction", "mean"),
        n_runs=("run", "nunique"),
    ).reset_index()
