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
    python run_batch.py --modes world1  # Only "world1" mode
"""

import subprocess
import os
import argparse
from datetime import datetime


def run_simulation(behavior_mode: str, add_knowledge: bool,
                   num_llm: int, run_num: int, output_dir: str,
                   steps: int = 365, real_llm: bool = True) -> bool:
    """Run a single simulation with given parameters."""
    cmd = [
        "python", "main.py",
        "--behavior-mode", behavior_mode,
        "--steps", str(steps),
        "--decision-start-week", "6",
        "--num-llm", str(num_llm),
        "--output", output_dir
    ]

    if real_llm:
        cmd.append("--real-llm")

    if add_knowledge:
        cmd.append("--add-knowledge")

    print(f"Running: {' '.join(cmd)}")

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if result.returncode != 0:
            print(f"  Error: {result.stderr[:200]}")
            return False
        print(f"  Completed: {output_dir}")
        return True
    except subprocess.TimeoutExpired:
        print("  Timeout!")
        return False
    except Exception as e:
        print(f"  Exception: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Batch simulation runner")
    parser.add_argument("--runs", type=int, default=10,
                        help="Runs per condition (default: 10)")
    parser.add_argument("--steps", type=int, default=365,
                        help="Simulation days (default: 365)")
    parser.add_argument("--modes", nargs="+", default=["world1", "world2"],
                        help="Behavior modes to run")
    parser.add_argument("--agent-types", nargs="+", default=["base", "ensemble"],
                        help="Agent types: base (1 LLM), ensemble (10 LLM)")
    parser.add_argument("--mock", action="store_true",
                        help="Use MockLLM instead of real LLM (for testing)")
    args = parser.parse_args()

    behavior_modes = args.modes
    knowledge_options = [False, True]
    agent_types = args.agent_types
    num_runs = args.runs

    # Map agent type to num_llm
    agent_type_to_llm = {"base": 1, "ensemble": 10}

    total_sims = len(behavior_modes) * len(knowledge_options) * len(agent_types) * num_runs

    print("=" * 60)
    print("Batch Simulation Runner")
    print("=" * 60)
    print(f"Steps: {args.steps}")
    print(f"Behavior modes: {behavior_modes}")
    print(f"Agent types: {agent_types}")
    print(f"Knowledge options: [without, with]")
    print(f"Runs per condition: {num_runs}")
    print(f"Total simulations: {total_sims}")
    print("=" * 60)

    success_count = 0
    fail_count = 0
    current = 0

    for mode in behavior_modes:
        for agent_type in agent_types:
            num_llm = agent_type_to_llm.get(agent_type, 1)
            for add_knowledge in knowledge_options:
                for run in range(1, num_runs + 1):
                    current += 1

                    # Generate output directory name
                    knowledge_suffix = "_knowledge" if add_knowledge else ""
                    output_dir = f"results/{mode}_{agent_type}{knowledge_suffix}_{run}"

                    print(f"\n[{current}/{total_sims}] {mode} agent={agent_type} knowledge={add_knowledge} run={run}")

                    if run_simulation(mode, add_knowledge, num_llm, run, output_dir,
                                       args.steps, real_llm=not args.mock):
                        success_count += 1
                    else:
                        fail_count += 1

    print("\n" + "=" * 60)
    print("Batch Simulation Complete!")
    print(f"Successful: {success_count}")
    print(f"Failed: {fail_count}")
    print("=" * 60)

    # Run analysis after simulations
    print("\nRunning analysis...")
    subprocess.run(["python", "analysis/generate_all_plots.py",
                    "--results-dir", "results",
                    "--output-dir", "analysis/output"])


if __name__ == "__main__":
    main()
