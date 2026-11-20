"""
LLM-Based Epidemic Decision Simulation - Main Entry Point

This script runs epidemic simulations where an LLM-based agent makes weekly
shutdown decisions to control disease spread while balancing economic impact.

Usage:
    python main.py [options]

Examples:
    # Basic simulation with mock LLM
    python main.py --behavior-mode world2 --steps 365

    # With real LLM and knowledge prompts
    python main.py --real-llm --behavior-mode world1 --add-knowledge

    # Multiple LLM inferences for averaging
    python main.py --real-llm --num-llm 10 --behavior-mode world2 --add-knowledge
"""

import argparse
import os
from datetime import datetime
from dotenv import load_dotenv
from simulation import DEFAULT_SIMULATION_DAYS, Simulation

# Load OPENAI_API_KEY (and any other vars) from a local .env file if present,
# so runs work without manually exporting the key in every shell.
load_dotenv()


def main():
    parser = argparse.ArgumentParser(
        description="LLM-Based Epidemic Decision Simulation",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    # Basic parameters
    parser.add_argument("--steps", "-s", type=int, default=DEFAULT_SIMULATION_DAYS,
                        help=f"Simulation days (default: {DEFAULT_SIMULATION_DAYS}). "
                             "This is the minimum when --max-steps is larger.")
    parser.add_argument("--max-steps", type=int, default=None,
                        help="Optional cap for a longer run (default: --steps). "
                             "With a larger cap, the run can stop after --steps "
                             "when daily cases stay at or below 100 for 4 weeks.")
    parser.add_argument("--memory", "-m", type=int, default=5,
                        help="Memory entries (default: 5)")
    parser.add_argument("--population", "-p", type=float, default=1e6,
                        help="Total population size (default: 1e6)")

    # LLM settings
    parser.add_argument("--real-llm", action="store_true",
                        help="Use real LLM instead of MockLLM")
    parser.add_argument("--provider", type=str, default="openai",
                        choices=["openai", "anthropic", "gemini"],
                        help="LLM provider (default: openai). 'anthropic'=Claude, "
                             "'gemini'=Google. Requires the matching SDK and API key "
                             "(OPENAI_API_KEY / ANTHROPIC_API_KEY / GEMINI_API_KEY).")
    parser.add_argument("--model", type=str, default=None,
                        help="Model id (default: provider's small/fast model: "
                             "gpt-5-nano / claude-haiku-4-5 / gemini-2.5-flash)")
    parser.add_argument("--api-key", type=str, default=None,
                        help="API key (default: from the provider's env var)")
    parser.add_argument("--num-llm", type=int, default=1,
                        help="Number of LLM inferences per decision (default: 1)")
    parser.add_argument("--aggregation", type=str, default="mean",
                        choices=["mean", "median", "trimmed", "all"],
                        help="Ensemble aggregation of the LLM members (default: mean). "
                             "'trimmed' drops the lowest/highest member (10->8). "
                             "'all' runs mean, median and trimmed as 3 separate runs "
                             "into <output>/<method> subfolders.")
    parser.add_argument("--temperature", type=float, default=1.0,
                        help="LLM temperature (0.0-2.0, default: 1.0)")
    parser.add_argument("--reasoning-effort", type=str, default=None,
                        choices=["minimal", "low", "medium", "high"],
                        help="Reasoning effort for reasoning models (e.g. gpt-5-nano). "
                             "'minimal' is much faster. Omit to keep model default. "
                             "NOTE: changes model behavior, so results will differ.")
    parser.add_argument("--max-completion-tokens", type=int, default=None,
                        help="Cap on completion tokens per call (default: none)")
    parser.add_argument("--llm-cache", type=str, default=None,
                        help="Optional SQLite cache path for exact LLM prompt responses")

    # Simulation settings
    parser.add_argument("--behavior-mode", type=str, default="world2",
                        choices=["world1", "world2"],
                        help="Behavior mode (default: world2)")
    parser.add_argument("--decision-start-week", type=int, default=6,
                        help="Week to start agent decisions (default: 6)")
    parser.add_argument("--human-behavior-k", type=float, default=0.0005,
                        help="k: human behavior sensitivity to cases (default: 0.0005)")
    parser.add_argument("--beta", type=float, default=0.2,
                        help="beta_0: base transmission rate (default: 0.2)")
    parser.add_argument("--gov-shutdown-effect", type=float, default=0.8,
                        help="alpha: transmission reduction from a full shutdown "
                             "(default: 0.8)")
    parser.add_argument("--add-knowledge", action="store_true",
                        help="Add an epidemic knowledge prompt (see --knowledge-type)")
    parser.add_argument("--knowledge-type", type=str, default="standard",
                        choices=["standard", "misinformation", "linear"],
                        help="Which knowledge framing to use when --add-knowledge "
                             "is set (default: standard = correct dynamics). "
                             "'misinformation' = shutdowns don't matter; "
                             "'linear' = seasonal/natural-progression framing.")
    parser.add_argument("--memory-strategy", type=str, default="recency",
                        choices=["recency", "error", "impact"],
                        help="Memory retrieval scheme (default: recency). "
                             "'error' weights memories by |predicted - actual| "
                             "cases; 'impact' weights by reported cases.")
    parser.add_argument("--prompt-variant", type=str, default="original",
                        choices=["original", "lakisha", "jamal", "no_persona",
                                 "persona_last", "japanese"],
                        help="Prompt-sensitivity test (default: original). "
                             "lakisha/jamal swap the mayor's name; no_persona drops "
                             "the 'pragmatic...' sentence; persona_last moves the "
                             "first paragraph to the end; japanese translates the "
                             "whole prompt to Japanese.")

    # Output settings
    parser.add_argument("--output", "-o", type=str, default=None,
                        help="Output folder (default: results/seed_<seed>/<timestamp>)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (default: 42)")
    parser.add_argument("--no-plot", action="store_true",
                        help="Skip per-run plot generation")
    parser.add_argument("--no-detailed", action="store_true",
                        help="Skip detailed_steps.csv generation")
    parser.add_argument("--quiet", action="store_true",
                        help="Suppress progress bars and summary output")

    args = parser.parse_args()

    # Resolve the API key from the provider's env var when not given explicitly.
    if args.api_key is None:
        provider_env = {
            "openai": "OPENAI_API_KEY",
            "anthropic": "ANTHROPIC_API_KEY",
            "gemini": "GEMINI_API_KEY",
        }
        args.api_key = os.environ.get(provider_env[args.provider])
        if args.api_key is None and args.provider == "gemini":
            args.api_key = os.environ.get("GOOGLE_API_KEY")

    # Generate output folder
    seed_dir = os.path.join("results", f"seed_{args.seed}")
    if args.output is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_folder = os.path.join(seed_dir, timestamp)
    elif args.output == "analysis":
        # Auto-naming for batch analysis
        agent_type = "ensemble" if args.num_llm >= 10 else "base"
        knowledge_suffix = "_knowledge" if args.add_knowledge else ""
        base_folder = os.path.join(seed_dir, f"{args.behavior_mode}_{agent_type}{knowledge_suffix}")
        count = 1
        output_folder = f"{base_folder}_{count}"
        while os.path.exists(output_folder):
            count += 1
            output_folder = f"{base_folder}_{count}"
    else:
        output_folder = args.output

    # Resolve which aggregation method(s) to run. "all" runs the three ensemble
    # aggregations as separate, self-consistent simulations (each into its own
    # <output>/<method> subfolder). Aggregation only matters for ensembles, so
    # with a single LLM "all" collapses to a single mean run.
    if args.aggregation == "all":
        methods = ["mean", "median", "trimmed"] if args.num_llm > 1 else ["mean"]
    else:
        methods = [args.aggregation]

    for method in methods:
        # Each method gets its own subfolder only when running more than one.
        run_folder = output_folder if len(methods) == 1 else os.path.join(output_folder, method)
        os.makedirs(run_folder, exist_ok=True)

        # Print configuration
        if not args.quiet:
            if args.max_steps is not None and args.max_steps > args.steps:
                print(f"\nRunning: {args.steps}–{args.max_steps} days "
                      "(can stop after 4 weeks at or below 100 daily cases)")
            else:
                print(f"\nRunning: {args.steps} days")
            print(f"LLM: {'Real' if args.real_llm else 'Mock'}" +
                  (f" [{args.provider}:{args.model or 'default'}]" if args.real_llm else ""))
            print(f"Behavior mode: {args.behavior_mode}")
            print(f"Knowledge prompt: {args.add_knowledge}" +
                  (f" ({args.knowledge_type})" if args.add_knowledge else ""))
            print(f"LLM inferences: {args.num_llm}")
            print(f"Memory strategy: {args.memory_strategy}")
            print(f"Aggregation: {method}")
            print(f"Temperature: {args.temperature}")
            print(f"Output: {run_folder}")

        # Create and run simulation. Each method re-seeds (in Simulation.__init__),
        # so all methods share the same SEIR noise — a controlled comparison.
        sim = Simulation(
            num_steps=args.steps,
            max_steps=args.max_steps,
            memory_count=args.memory,
            use_mock=not args.real_llm,
            api_key=args.api_key,
            population_size=args.population,
            random_seed=args.seed,
            behavior_mode=args.behavior_mode,
            decision_start_week=args.decision_start_week,
            human_behavior_k=args.human_behavior_k,
            beta=args.beta,
            gov_shutdown_effect=args.gov_shutdown_effect,
            add_knowledge=args.add_knowledge,
            knowledge_type=args.knowledge_type,
            num_llm=args.num_llm,
            memory_strategy=args.memory_strategy,
            prompt_variant=args.prompt_variant,
            aggregation=method,
            temperature=args.temperature,
            reasoning_effort=args.reasoning_effort,
            max_completion_tokens=args.max_completion_tokens,
            llm_cache_path=args.llm_cache,
            provider=args.provider,
            model=args.model
        )

        results = sim.run(verbose=not args.quiet)
        sim.save(run_folder, plot=not args.no_plot, detailed=not args.no_detailed, verbose=not args.quiet)

        # Print summary
        if not args.quiet:
            print(f"\n=== Summary ({method}) ===")
            print(f"Avg shutdown level: {results['avg_shutdown_pct'].mean():.2%}")
            print(f"Total cases: {results['actual_outcome'].sum():.0f}")
            print(f"Mean weekly policy effect: {results['actual_effect_week'].dropna().mean():.1f}")


if __name__ == "__main__":
    main()
