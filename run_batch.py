"""
Batch Simulation Runner

Runs simulations for all experimental conditions:
- behavior_mode: ["world1", "world2"]
- add_knowledge: [False, True]
- agent_type: ["base", "ensemble"] (1 LLM vs 10 LLM)
- 10 runs per condition

Total: 2 modes x 2 knowledge x 2 agent_types x 10 runs = 80 simulations

Usage:
    python run_batch.py                 # Run with real LLM (requires API key)
    python run_batch.py --mock          # Run with MockLLM (for testing)
    python run_batch.py --runs 5        # 5 runs per condition
    python run_batch.py --steps 100     # 100 days per simulation
    python run_batch.py --seed 21       # Results under results/seed_21
    python run_batch.py --modes world1  # Only "world1" mode
    python run_batch.py --jobs 8        # Run 8 simulations in parallel (faster)
"""

import subprocess
import os
import argparse
import csv
import sys
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm


DEFAULT_SEED = 42
DEFAULT_PROMPT_VARIANT = "original"
PROMPT_VARIANTS = (DEFAULT_PROMPT_VARIANT, "lakisha", "jamal",
                   "no_persona", "persona_last", "japanese")

# Folder-name suffix for non-standard knowledge framings (only used when
# add_knowledge is True). "standard" keeps the existing _knowledge naming.
KNOWLEDGE_TYPE_SUFFIX = {"standard": "", "misinformation": "_misinfo", "linear": "_linear"}

# Folder-name suffix per provider. "openai" keeps the existing naming.
PROVIDER_SUFFIX = {"openai": "", "anthropic": "_claude", "gemini": "_gemini"}

# SEIR parameter baselines (the "now" values). A run at all three baselines uses
# no parameter suffix, so it stays identical to the existing runs.
BASE_BETA = 0.2     # beta_0 : base transmission rate
BASE_ALPHA = 0.8    # alpha  : transmission reduction from a full shutdown
BASE_K = 0.0005     # k      : human behavior sensitivity to cases


def model_suffix(model: str) -> str:
    """Folder suffix for an explicit --model (default model => no suffix)."""
    if not model:
        return ""
    safe = "".join(c if c.isalnum() else "-" for c in model).strip("-")
    while "--" in safe:
        safe = safe.replace("--", "-")
    return f"_{safe}"


def param_suffix(beta: float, alpha: float, k: float) -> str:
    """Folder suffix encoding any SEIR params that differ from baseline."""
    parts = []
    if beta != BASE_BETA:
        parts.append(f"b{beta:g}")
    if alpha != BASE_ALPHA:
        parts.append(f"a{alpha:g}")
    if k != BASE_K:
        parts.append(f"k{k:g}")
    return ("_" + "_".join(parts)) if parts else ""


def build_param_sets(betas, alphas, ks, oat: bool):
    """Build the list of (beta, alpha, k) triples to run.

    With oat=True (one-at-a-time): the baseline plus, for each parameter, every
    requested value while the other two stay at baseline. Otherwise the full
    Cartesian product of the three lists (default lists = baselines = 1 set).
    """
    if oat:
        sets = {(BASE_BETA, BASE_ALPHA, BASE_K)}
        sets.update((b, BASE_ALPHA, BASE_K) for b in betas)
        sets.update((BASE_BETA, a, BASE_K) for a in alphas)
        sets.update((BASE_BETA, BASE_ALPHA, k) for k in ks)
        return sorted(sets)
    return [(b, a, k) for b in betas for a in alphas for k in ks]


def output_dir_for(results_dir: str, behavior_mode: str, agent_type: str,
                   add_knowledge: bool, run_num: int, aggregation: str = "mean",
                   memory_strategy: str = "recency",
                   knowledge_type: str = "standard",
                   params: tuple = (BASE_BETA, BASE_ALPHA, BASE_K),
                   provider: str = "openai", model: str = None,
                   prompt_variant: str = DEFAULT_PROMPT_VARIANT) -> str:
    """Build the output directory for a condition.

    Non-default aggregations / memory strategies / knowledge framings / SEIR
    params / providers / models / prompt variants get a suffix (e.g. world1_ensemble_median_1,
    world1_base_error_1, world1_base_knowledge_misinfo_1, world1_base_b0.15_1,
    world1_base_claude_1, world1_base_claude_claude-opus-4-8_1) so they don't
    collide with the existing baseline runs.
    """
    knowledge_suffix = "_knowledge" if add_knowledge else ""
    # The knowledge framing only qualifies a knowledge run.
    ktype_suffix = KNOWLEDGE_TYPE_SUFFIX.get(knowledge_type, "") if add_knowledge else ""
    agg_suffix = "" if aggregation == "mean" else f"_{aggregation}"
    mem_suffix = "" if memory_strategy == "recency" else f"_{memory_strategy}"
    prov_suffix = PROVIDER_SUFFIX.get(provider, f"_{provider}")
    mdl_suffix = model_suffix(model)  # only when --model overrides the default
    psuffix = param_suffix(*params)
    prompt_suffix = "" if prompt_variant == DEFAULT_PROMPT_VARIANT else f"_{prompt_variant}"
    return os.path.join(
        results_dir,
        f"{behavior_mode}_{agent_type}{knowledge_suffix}{ktype_suffix}{agg_suffix}"
        f"{mem_suffix}{prov_suffix}{mdl_suffix}{psuffix}{prompt_suffix}_{run_num}"
    )


def _effective_max_steps(steps: int, max_steps: int) -> int:
    return steps if max_steps is None else max(steps, max_steps)


def _steps_file_is_complete(steps_path: str, expected_steps: int,
                            max_steps: int = None) -> bool:
    if not os.path.isfile(steps_path) or os.path.getsize(steps_path) == 0:
        return False

    try:
        with open(steps_path, "r", newline="") as f:
            rows = csv.reader(f)
            next(rows, None)  # Skip the header.
            days = sum(1 for row in rows if row)
            return days >= expected_steps and (max_steps is None or days <= max_steps)
    except (OSError, csv.Error):
        return False


def completed_run_exists(output_dir: str, steps: int, use_mock: bool,
                         behavior_mode: str, add_knowledge: bool,
                         num_llm: int, reasoning_effort: str = None,
                         max_completion_tokens: int = None,
                         aggregation: str = "mean",
                         memory_strategy: str = "recency",
                         knowledge_type: str = "standard",
                         params: tuple = (BASE_BETA, BASE_ALPHA, BASE_K),
                         provider: str = "openai", model: str = None,
                         seed: int = DEFAULT_SEED, max_steps: int = None,
                         prompt_variant: str = DEFAULT_PROMPT_VARIANT) -> bool:
    """Return True when an existing output looks complete for this condition."""
    max_steps = _effective_max_steps(steps, max_steps)
    steps_path = os.path.join(output_dir, "steps.csv")
    if not _steps_file_is_complete(steps_path, steps, max_steps):
        return False

    settings_path = os.path.join(output_dir, "settings.json")
    try:
        with open(settings_path, "r") as f:
            settings = json.load(f)
    except (OSError, json.JSONDecodeError):
        return False

    sim_settings = settings.get("simulation_settings", {})
    expected = {
        "num_steps": steps,
        "max_steps": max_steps,
        "random_seed": seed,
        "use_mock_llm": use_mock,
        "behavior_mode": behavior_mode,
        "add_knowledge": add_knowledge,
        "num_llm": num_llm,
        "reasoning_effort": reasoning_effort,
        "max_completion_tokens": max_completion_tokens,
    }
    if not all(sim_settings.get(key) == value for key, value in expected.items()):
        return False

    # Older baseline runs predate prompt variants.
    if sim_settings.get("prompt_variant", DEFAULT_PROMPT_VARIANT) != prompt_variant:
        return False

    # Older mean runs predate the aggregation field (stored as None); treat that
    # as "mean" so they still count as completed for an aggregation="mean" run.
    saved_agg = sim_settings.get("aggregation") or "mean"
    if saved_agg != aggregation:
        return False

    # Older runs predate the memory_strategy field (stored as None/absent);
    # treat that as "recency".
    saved_mem = sim_settings.get("memory_strategy") or "recency"
    if saved_mem != memory_strategy:
        return False

    # Older runs predate the knowledge_type field (stored as None/absent);
    # treat that as "standard".
    saved_ktype = sim_settings.get("knowledge_type") or "standard"
    if saved_ktype != knowledge_type:
        return False

    # Older runs predate the provider field (stored as None/absent); treat as
    # "openai".
    saved_provider = sim_settings.get("provider") or "openai"
    if saved_provider != provider:
        return False

    # When an explicit --model was requested, require it to match (None = the
    # provider default, in which case any recorded model is accepted).
    if model is not None and sim_settings.get("model") != model:
        return False

    seir_params = settings.get("seir_params", {})
    expected_seir = {
        "I0": 100.0,
        "E0": 40.0,
    }
    if not all(seir_params.get(key) == value for key, value in expected_seir.items()):
        return False

    # SEIR sweep parameters. Older runs predate explicit sweeps, so missing
    # fields default to the baselines.
    beta, alpha, k = params
    if seir_params.get("beta", BASE_BETA) != beta:
        return False
    if seir_params.get("human_behavior_k", BASE_K) != k:
        return False
    saved_alpha = settings.get("constants", {}).get("gov_shutdown_effect", BASE_ALPHA)
    if saved_alpha != alpha:
        return False
    return True


def write_failure_log(output_dir: str, cmd: list[str], stdout: str, stderr: str):
    """Persist full child-process output for debugging without flooding tqdm."""
    os.makedirs(output_dir, exist_ok=True)
    log_path = os.path.join(output_dir, "run_error.log")
    with open(log_path, "w") as f:
        f.write("Command:\n")
        f.write(" ".join(cmd))
        f.write("\n\n--- stdout ---\n")
        f.write(stdout or "")
        f.write("\n\n--- stderr ---\n")
        f.write(stderr or "")


def run_simulation(behavior_mode: str, add_knowledge: bool,
                   num_llm: int, run_num: int, output_dir: str,
                   steps: int = 365, real_llm: bool = True,
                   timeout: int = None, no_detailed: bool = False,
                   skip_existing: bool = False,
                   reasoning_effort: str = None,
                   max_completion_tokens: int = None,
                   llm_cache_path: str = None,
                   aggregation: str = "mean",
                   max_steps: int = None,
                   memory_strategy: str = "recency",
                   knowledge_type: str = "standard",
                   params: tuple = (BASE_BETA, BASE_ALPHA, BASE_K),
                   provider: str = "openai",
                   model: str = None,
                   seed: int = DEFAULT_SEED,
                   prompt_variant: str = DEFAULT_PROMPT_VARIANT) -> str:
    """Run a single simulation with given parameters."""
    max_steps = _effective_max_steps(steps, max_steps)
    if skip_existing and completed_run_exists(
        output_dir,
        steps,
        use_mock=not real_llm,
        behavior_mode=behavior_mode,
        add_knowledge=add_knowledge,
        num_llm=num_llm,
        reasoning_effort=reasoning_effort,
        max_completion_tokens=max_completion_tokens,
        aggregation=aggregation,
        memory_strategy=memory_strategy,
        knowledge_type=knowledge_type,
        params=params,
        provider=provider,
        model=model,
        seed=seed,
        max_steps=max_steps,
        prompt_variant=prompt_variant
    ):
        return "skipped"

    # Per-run plots/progress/summary are redundant during a batch (analysis is
    # run once at the end), so suppress them to cut per-process overhead.
    cmd = [
        sys.executable, "main.py",
        "--behavior-mode", behavior_mode,
        "--steps", str(steps),
        "--max-steps", str(max_steps),
        "--seed", str(seed),
        "--decision-start-week", "6",
        "--num-llm", str(num_llm),
        "--prompt-variant", prompt_variant,
        "--output", output_dir,
        "--no-plot",
        "--quiet"
    ]

    if real_llm:
        cmd.append("--real-llm")

    if add_knowledge:
        cmd.append("--add-knowledge")

    if no_detailed:
        cmd.append("--no-detailed")

    if reasoning_effort is not None:
        cmd.extend(["--reasoning-effort", reasoning_effort])

    if max_completion_tokens is not None:
        cmd.extend(["--max-completion-tokens", str(max_completion_tokens)])

    if aggregation != "mean":
        cmd.extend(["--aggregation", aggregation])

    if memory_strategy != "recency":
        cmd.extend(["--memory-strategy", memory_strategy])

    if add_knowledge and knowledge_type != "standard":
        cmd.extend(["--knowledge-type", knowledge_type])

    # SEIR sweep parameters (only when they differ from baseline, so baseline
    # runs keep a clean command and stay identical to existing runs).
    beta, alpha, k = params
    if beta != BASE_BETA:
        cmd.extend(["--beta", str(beta)])
    if alpha != BASE_ALPHA:
        cmd.extend(["--gov-shutdown-effect", str(alpha)])
    if k != BASE_K:
        cmd.extend(["--human-behavior-k", str(k)])

    # LLM provider / model (openai is the default, kept clean).
    if provider != "openai":
        cmd.extend(["--provider", provider])
    if model is not None:
        cmd.extend(["--model", model])

    if llm_cache_path is not None:
        cmd.extend(["--llm-cache", llm_cache_path])

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if result.returncode != 0:
            write_failure_log(output_dir, cmd, result.stdout, result.stderr)
            tqdm.write(f"  Error [{output_dir}]: {result.stderr[-1200:]}")
            return "failed"
        return "success"
    except subprocess.TimeoutExpired:
        tqdm.write(f"  Timeout [{output_dir}] after {timeout}s")
        return "failed"
    except Exception as e:
        tqdm.write(f"  Exception [{output_dir}]: {e}")
        return "failed"


def main():
    parser = argparse.ArgumentParser(description="Batch simulation runner")
    parser.add_argument("--runs", type=int, default=10,
                        help="Runs per condition (default: 10)")
    parser.add_argument("--steps", type=int, default=365,
                        help="Days per run, or minimum days with a higher --max-steps (default: 365)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help=f"Local random seed for all runs (default: {DEFAULT_SEED})")
    parser.add_argument("--max-steps", type=int, default=None,
                        help="Maximum days per run (defaults to --steps). A higher "
                             "value enables the low-case stopping rule after --steps.")
    parser.add_argument("--modes", nargs="+", default=["world1", "world2"],
                        help="Behavior modes to run")
    parser.add_argument("--knowledge", type=str, default="both",
                        choices=["no", "yes", "both"],
                        help="Knowledge prompt conditions to run (default: both). "
                             "'no' = base setting only, 'yes' = knowledge only.")
    parser.add_argument("--agent-types", nargs="+", default=["base", "ensemble"],
                        help="Agent types: base (1 LLM), ensemble (10 LLM)")
    parser.add_argument("--aggregations", nargs="+", default=["mean"],
                        choices=["mean", "median", "trimmed"],
                        help="Ensemble aggregation method(s) to run (default: mean). "
                             "e.g. --aggregations median trimmed. Non-mean runs go to "
                             "<mode>_<agent>[_knowledge]_<aggregation>_<run> folders.")
    parser.add_argument("--memory-strategies", nargs="+", default=["recency"],
                        choices=["recency", "error", "impact"],
                        help="Memory retrieval scheme(s) to run (default: recency). "
                             "e.g. --memory-strategies error impact. Non-recency runs "
                             "go to <...>_<strategy>_<run> folders.")
    parser.add_argument("--prompt-variants", nargs="+", choices=PROMPT_VARIANTS,
                        default=[DEFAULT_PROMPT_VARIANT],
                        help="Prompt variant(s) to run (default: original). "
                             "Non-original runs go to <...>_<variant>_<run> folders.")
    parser.add_argument("--knowledge-types", nargs="+", default=["standard"],
                        choices=["standard", "misinformation", "linear"],
                        help="Knowledge framing(s) to run, applied only to knowledge "
                             "conditions (default: standard). e.g. --knowledge-types "
                             "misinformation linear. Non-standard runs go to "
                             "<mode>_<agent>_knowledge_<misinfo|linear>_<run> folders. "
                             "No-knowledge conditions are unaffected (run once).")
    parser.add_argument("--betas", nargs="+", type=float, default=[BASE_BETA],
                        help=f"SEIR beta_0 value(s) to sweep (default: {BASE_BETA}).")
    parser.add_argument("--gov-shutdown-effects", nargs="+", type=float, default=[BASE_ALPHA],
                        help=f"alpha value(s): full-shutdown reduction (default: {BASE_ALPHA}).")
    parser.add_argument("--human-behavior-ks", nargs="+", type=float, default=[BASE_K],
                        help=f"k value(s): behavior sensitivity (default: {BASE_K}).")
    parser.add_argument("--oat", action="store_true",
                        help="One-at-a-time SEIR sweep: run the baseline plus each "
                             "--betas/--gov-shutdown-effects/--human-behavior-ks value "
                             "with the other two held at baseline (instead of the full "
                             "Cartesian product). Non-baseline runs go to "
                             "<...>_b<beta>/_a<alpha>/_k<k>_<run> folders.")
    parser.add_argument("--providers", nargs="+", default=["openai"],
                        choices=["openai", "anthropic", "gemini"],
                        help="LLM provider(s) to run (default: openai). e.g. "
                             "--providers anthropic gemini. Non-openai runs go to "
                             "<...>_claude/_gemini_<run> folders. Needs the matching "
                             "SDK and API key.")
    parser.add_argument("--model", type=str, default=None,
                        help="Model id override (default: each provider's small/fast "
                             "model). Best used with a single --providers value.")
    parser.add_argument("--mock", action="store_true",
                        help="Use MockLLM instead of real LLM (for testing)")
    parser.add_argument("--skip-analysis", action="store_true",
                        help="Skip analysis after simulations")
    parser.add_argument("--jobs", "-j", type=int, default=None,
                        help="Number of simulations to run in parallel. "
                             "Default: min(8, CPU count) for --mock, 2 for real LLM.")
    parser.add_argument("--parallel-workers", type=int, default=None,
                        help="Alias for --jobs")
    parser.add_argument("--timeout", type=int, default=None,
                        help="Per-simulation timeout in seconds (default: none)")
    parser.add_argument("--skip-existing", action="store_true",
                        help="Skip output directories whose steps.csv/settings.json already match the requested run")
    parser.add_argument("--results-dir", type=str, default="results",
                        help="Parent directory for seed_<n> result folders (default: results)")
    parser.add_argument("--no-detailed", action="store_true",
                        help="Skip detailed_steps.csv generation in each run (faster, less disk)")
    parser.add_argument("--reasoning-effort", type=str, default=None,
                        choices=["minimal", "low", "medium", "high"],
                        help="Reasoning effort passed to each run (e.g. 'minimal' for "
                             "much faster calls). Omit to keep model default. "
                             "NOTE: changes model behavior, so results will differ.")
    parser.add_argument("--max-completion-tokens", type=int, default=None,
                        help="Cap on completion tokens per call (default: none)")
    parser.add_argument("--llm-cache", type=str, default=None,
                        help="Optional SQLite cache path shared by all real-LLM runs")
    args = parser.parse_args()

    max_steps = _effective_max_steps(args.steps, args.max_steps)
    seed_folder = f"seed_{args.seed}"
    seed_results_dir = os.path.join(args.results_dir, seed_folder)
    behavior_modes = args.modes
    knowledge_options = {"no": [False], "yes": [True], "both": [False, True]}[args.knowledge]
    agent_types = args.agent_types
    prompt_variants = list(dict.fromkeys(args.prompt_variants))
    num_runs = args.runs
    jobs = args.parallel_workers if args.parallel_workers is not None else args.jobs
    if jobs is None:
        jobs = min(8, os.cpu_count() or 4) if args.mock else 2
    jobs = max(1, jobs)

    # Map agent type to num_llm
    agent_type_to_llm = {"base": 1, "ensemble": 10}

    # Flatten all conditions so a single progress bar tracks the whole batch.
    # Aggregation only matters for ensembles, so base agents always use "mean"
    # (and are never duplicated across aggregation methods).
    param_sets = build_param_sets(args.betas, args.gov_shutdown_effects,
                                  args.human_behavior_ks, args.oat)

    conditions = [
        (mode, agent_type, add_knowledge, run, agent_type_to_llm.get(agent_type, 1),
         aggregation, memory_strategy, knowledge_type, params, provider, prompt_variant,
         output_dir_for(seed_results_dir, mode, agent_type, add_knowledge, run,
                        aggregation, memory_strategy, knowledge_type, params, provider,
                        args.model, prompt_variant))
        for mode in behavior_modes
        for agent_type in agent_types
        for add_knowledge in knowledge_options
        # Knowledge framing only varies for knowledge conditions; no-knowledge
        # conditions run exactly once (knowledge_type is irrelevant there).
        for knowledge_type in (args.knowledge_types if add_knowledge else ["standard"])
        for aggregation in args.aggregations
        for memory_strategy in args.memory_strategies
        for params in param_sets
        for provider in args.providers
        for prompt_variant in prompt_variants
        for run in range(1, num_runs + 1)
        if aggregation == "mean" or agent_type_to_llm.get(agent_type, 1) > 1
    ]
    total_sims = len(conditions)

    print("=" * 60)
    print("Batch Simulation Runner")
    print("=" * 60)
    print(f"Steps: {args.steps}")
    print(f"Behavior modes: {behavior_modes}")
    print(f"Agent types: {agent_types}")
    print(f"Knowledge options: {['with' if k else 'without' for k in knowledge_options]}")
    print(f"Aggregations: {args.aggregations}")
    print(f"Memory strategies: {args.memory_strategies}")
    print(f"Prompt variants: {prompt_variants}")
    print(f"Knowledge types: {args.knowledge_types}")
    print(f"Providers: {args.providers}" + (f" (model={args.model})" if args.model else ""))
    print(f"SEIR param sets ({'OAT' if args.oat else 'grid'}): {param_sets}")
    print(f"Max steps (cap): {max_steps}")
    print(f"Runs per condition: {num_runs}")
    print(f"Total simulations: {total_sims}")
    print(f"Parallel jobs: {jobs}")
    print(f"Results directory: {seed_results_dir}")
    print(f"Skip existing: {args.skip_existing}")
    print(f"Save detailed outputs: {not args.no_detailed}")
    print(f"LLM cache: {args.llm_cache}")
    print("=" * 60)

    status_counts = {"success": 0, "failed": 0, "skipped": 0}

    def launch(condition):
        """Run one simulation; returns (condition, status)."""
        (mode, agent_type, add_knowledge, run, num_llm, aggregation,
         memory_strategy, knowledge_type, params, provider, prompt_variant, output_dir) = condition
        status = run_simulation(
            mode, add_knowledge, num_llm, run, output_dir,
            args.steps, real_llm=not args.mock,
            timeout=args.timeout,
            no_detailed=args.no_detailed,
            skip_existing=args.skip_existing,
            reasoning_effort=args.reasoning_effort,
            max_completion_tokens=args.max_completion_tokens,
            llm_cache_path=args.llm_cache,
            aggregation=aggregation,
            max_steps=max_steps,
            memory_strategy=memory_strategy,
            knowledge_type=knowledge_type,
            params=params,
            provider=provider,
            model=args.model,
            seed=args.seed,
            prompt_variant=prompt_variant
        )
        return condition, status

    # Simulations are independent, so run them concurrently. Wall-clock time is
    # dominated by LLM latency (I/O), so threads + subprocesses parallelize well.
    with tqdm(total=len(conditions), desc="Batch", unit="sim") as pbar:
        with ThreadPoolExecutor(max_workers=jobs) as executor:
            future_to_condition = {
                executor.submit(launch, condition): condition
                for condition in conditions
            }
            for future in as_completed(future_to_condition):
                fallback_condition = future_to_condition[future]
                try:
                    condition, status = future.result()
                except Exception as e:
                    condition = fallback_condition
                    tqdm.write(f"  Exception [{condition}]: {e}")
                    status = "failed"
                if status not in status_counts:
                    status = "failed"
                status_counts[status] += 1
                (mode, agent_type, add_knowledge, run, _, aggregation,
                 memory_strategy, knowledge_type, params, provider, prompt_variant, _) = condition
                knowledge_flag = ("k:" + knowledge_type[:6]) if add_knowledge else "-"
                psuf = param_suffix(*params) or "base"
                pbar.set_postfix_str(
                    f"{mode}/{agent_type}/{provider}/{knowledge_flag}/{aggregation}/"
                    f"{memory_strategy}/{psuf}/{prompt_variant}/run{run} "
                    f"ok={status_counts['success']} skip={status_counts['skipped']} "
                    f"fail={status_counts['failed']}"
                )
                pbar.update(1)

    print("\n" + "=" * 60)
    print("Batch Simulation Complete!")
    print(f"Successful: {status_counts['success']}")
    print(f"Skipped: {status_counts['skipped']}")
    print(f"Failed: {status_counts['failed']}")
    print("=" * 60)

    if args.skip_analysis:
        return

    # Run analysis after simulations
    print("\nRunning analysis...")
    analysis_output_dir = os.path.join("analysis", "output")
    if args.seed != DEFAULT_SEED:
        analysis_output_dir = os.path.join(analysis_output_dir, seed_folder)
    analysis_env = os.environ.copy()
    mpl_config_dir = os.path.abspath(os.path.join("analysis", "output", ".mplconfig"))
    xdg_cache_home = os.path.abspath(os.path.join("analysis", "output", ".cache"))
    os.makedirs(mpl_config_dir, exist_ok=True)
    os.makedirs(xdg_cache_home, exist_ok=True)
    analysis_env.setdefault("MPLCONFIGDIR", mpl_config_dir)
    analysis_env.setdefault("XDG_CACHE_HOME", xdg_cache_home)

    analysis_result = subprocess.run(
        [sys.executable, "analysis/generate_all_plots.py",
         "--results-dir", seed_results_dir,
         "--output-dir", analysis_output_dir],
        env=analysis_env
    )
    if analysis_result.returncode != 0:
        print(f"Analysis failed with exit code {analysis_result.returncode}")


if __name__ == "__main__":
    main()
