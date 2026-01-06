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
from simulation import Simulation


def main():
    parser = argparse.ArgumentParser(
        description="LLM-Based Epidemic Decision Simulation",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    # Basic parameters
    parser.add_argument("--steps", "-s", type=int, default=365,
                        help="Simulation days (default: 365)")
    parser.add_argument("--memory", "-m", type=int, default=5,
                        help="Memory entries (default: 5)")
    parser.add_argument("--population", "-p", type=float, default=1e6,
                        help="Total population size (default: 1e6)")

    # LLM settings
    parser.add_argument("--real-llm", action="store_true",
                        help="Use real LLM instead of MockLLM")
    parser.add_argument("--api-key", type=str, default=os.environ.get("OPENAI_API_KEY"),
                        help="OpenAI API key")
    parser.add_argument("--num-llm", type=int, default=1,
                        help="Number of LLM inferences per decision (default: 1)")
    parser.add_argument("--temperature", type=float, default=1.0,
                        help="LLM temperature (0.0-2.0, default: 1.0)")

    # Simulation settings
    parser.add_argument("--behavior-mode", type=str, default="world2",
                        choices=["world1", "world2"],
                        help="Behavior mode (default: world2)")
    parser.add_argument("--decision-start-week", type=int, default=6,
                        help="Week to start agent decisions (default: 6)")
    parser.add_argument("--human-behavior-k", type=float, default=0.0005,
                        help="Human behavior sensitivity (default: 0.0005)")
    parser.add_argument("--add-knowledge", action="store_true",
                        help="Add epidemic knowledge to prompts")

    # Output settings
    parser.add_argument("--output", "-o", type=str, default=None,
                        help="Output folder (default: auto-generated)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (default: 42)")

    args = parser.parse_args()

    # Generate output folder
    if args.output is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_folder = f"results/{timestamp}"
    elif args.output == "analysis":
        # Auto-naming for batch analysis
        agent_type = "ensemble" if args.num_llm >= 10 else "base"
        knowledge_suffix = "_knowledge" if args.add_knowledge else ""
        base_folder = f"results/{args.behavior_mode}_{agent_type}{knowledge_suffix}"
        count = 1
        output_folder = f"{base_folder}_{count}"
        while os.path.exists(output_folder):
            count += 1
            output_folder = f"{base_folder}_{count}"
    else:
        output_folder = args.output

    os.makedirs(output_folder, exist_ok=True)

    # Print configuration
    print(f"Running: {args.steps} days")
    print(f"LLM: {'Real' if args.real_llm else 'Mock'}")
    print(f"Behavior mode: {args.behavior_mode}")
    print(f"Knowledge prompt: {args.add_knowledge}")
    print(f"LLM inferences: {args.num_llm}")
    print(f"Temperature: {args.temperature}")
    print(f"Output: {output_folder}")

    # Create and run simulation
    sim = Simulation(
        num_steps=args.steps,
        memory_count=args.memory,
        use_mock=not args.real_llm,
        api_key=args.api_key,
        population_size=args.population,
        random_seed=args.seed,
        behavior_mode=args.behavior_mode,
        decision_start_week=args.decision_start_week,
        human_behavior_k=args.human_behavior_k,
        add_knowledge=args.add_knowledge,
        num_llm=args.num_llm,
        temperature=args.temperature
    )

    results = sim.run(verbose=True)
    sim.save(output_folder)

    # Print summary
    print(f"\n=== Summary ===")
    print(f"Avg shutdown level: {results['avg_shutdown_pct'].mean():.2%}")
    print(f"Total cases: {results['actual_outcome'].sum():.0f}")


if __name__ == "__main__":
    main()
