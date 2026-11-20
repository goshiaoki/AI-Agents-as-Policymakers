# AI Agents as Policymakers in Simulated Epidemics

A simulation framework for studying how Large Language Model (LLM)-based generative AI agents make policy decisions during epidemic outbreaks.

**Authors:** Anonymous (redacted for peer review)  
**Affiliation:** Redacted for peer review


## Key Features

### Policymaker Agent
- **Persona**: The agent role-plays as "Jennifer," a pragmatic city mayor balancing public health with economic considerations
- **Decision Task**: Weekly business restriction levels (0-100%)
- **Outputs**: Case predictions (with/without policy), restriction decision, and reasoning

### Memory Architecture
- Recency-weighted stochastic retrieval of past decisions and outcomes
- Memory stores tuples of (week, restriction level, actual cases)
- Retrieval probability: `w_i ∝ exp(0.1 × (i - n))` where `i` is memory index

### Two World Models

| World | Name | Description |
|-------|------|-------------|
| World 1 | Policy Feedback | Standard SEIR model where only government policy affects transmission |
| World 2 | Behavioral Adaptation | Modified SEIRb model where both policy and voluntary public behavior affect transmission |

### Four Agent Configurations

| Condition | Agents | Knowledge | Description |
|-----------|--------|-----------|-------------|
| Base | 1 | No | Standard single-agent simulation |
| Knowledge | 1 | Yes | Agent receives systems-level knowledge about epidemic feedback loops |
| Ensemble | 10 | No | Decisions and forecasts averaged across 10 independent agent instances (10 LLM calls per decision that share the same prompt and retrieved memories) |
| Ensemble + Knowledge | 10 | Yes | Ensemble averaging combined with knowledge intervention |

## SEIR Model

The epidemic dynamics follow a Susceptible–Exposed–Infectious–Recovered (SEIR) compartmental model:

```
dS/dt = -β(SI/N)
dE/dt = β(SI/N) - E/L
dI/dt = E/L - I/D
dR/dt = I/D
```

where the transmission rate is decomposed as: `β = β₀ × b × g × ε`

- `β₀`: Baseline infectivity (0.2 day⁻¹)
- `g = 1 - αG`: Government restriction effect (α = 0.8)
- `b` is the voluntary-behavior multiplier. In World 1, `b = 1`. In World 2, `b_w = 1 / (1 + k × C̄_{w-1})`, where `C̄_{w-1}` is the mean of daily reported cases over the preceding seven days. The model uses zero in the first week and updates the mean at each weekly decision point, holding it fixed until the next one.
- `ε`: Daily stochastic noise ~ Uniform(0.5, 1.5)

### Model Parameters

| Parameter | Symbol | Value |
|-----------|--------|-------|
| Population size | N | 10⁶ |
| Initial exposed | E₀ | 40 |
| Initial infected | I₀ | 100 |
| Baseline transmission rate | β₀ | 0.2 day⁻¹ |
| Latent period | L | 4 days |
| Infectious period | D | 10 days |
| Government decision effect | α | 0.8 |
| Human behavior sensitivity | k | 5 × 10⁻⁴ |

## Installation

Use Python 3.10 or later.

```bash
# Clone the repository
git clone REPO_URL
cd AI-Agents-as-Policymakers

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Set OpenAI API key
export OPENAI_API_KEY="your-api-key-here"
```

## Usage

### Single Simulation Run

```bash
# World 1 without knowledge (Base)
python main.py --behavior-mode world1 --real-llm

# World 2 with knowledge intervention
python main.py --behavior-mode world2 --add-knowledge --real-llm

# World 1 with ensemble (10 agents)
python main.py --behavior-mode world1 --num-llm 10 --real-llm
```

Single runs are saved to `results/seed_<seed>/<timestamp>/` by default. Use `--seed N`
to select a seed (default: 42), or `--output PATH` to set the exact run directory.
`--output analysis` uses numbered, condition-based folders under the selected seed.

### Command Line Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `--steps` | Fixed run length, or the minimum when `--max-steps` is larger | 365 |
| `--max-steps` | Optional cap for an extended run, at least `--steps` | Same as `--steps` |
| `--memory` | Memory entries to retrieve | 5 |
| `--population` | Total population size | 10⁶ |
| `--real-llm` | Send requests to the selected LLM provider | False (`MockLLM`) |
| `--provider` | LLM provider (`openai`, `anthropic`, or `gemini`) | `openai` |
| `--model` | Override the selected provider's model ID | Provider default |
| `--api-key` | API key for the selected provider | Provider environment variable |
| `--num-llm` | Number of LLM inferences per decision | 1 |
| `--aggregation` | Ensemble aggregation (`mean`, `median`, `trimmed`, or `all` for three separate runs) | `mean` |
| `--temperature` | Sampling temperature for LLM calls, subject to provider and model limits | 1.0 |
| `--reasoning-effort` | Reasoning effort for supported OpenAI models (`minimal`, `low`, `medium`, or `high`) | Model default |
| `--max-completion-tokens` | Override the completion token cap | Not set |
| `--llm-cache` | SQLite file for caching exact prompt responses | Disabled |
| `--behavior-mode` | World model (`world1` or `world2`) | world2 |
| `--decision-start-week` | Week to start agent decisions | 6 |
| `--human-behavior-k` | Human behavior sensitivity coefficient | 0.0005 |
| `--beta` | Baseline transmission rate β₀ | 0.2 |
| `--gov-shutdown-effect` | Transmission reduction from a full shutdown (α) | 0.8 |
| `--add-knowledge` | Include knowledge intervention | False |
| `--knowledge-type` | Knowledge framing (`standard`, `misinformation`, or `linear`) when `--add-knowledge` is set | `standard` |
| `--memory-strategy` | Memory retrieval weighting (`recency`, `error`, or `impact`) | `recency` |
| `--prompt-variant` | Prompt sensitivity variant (`original`, `lakisha`, `jamal`, `no_persona`, `persona_last`, or `japanese`) | `original` |
| `--output` | Output folder | `results/seed_<seed>/<timestamp>/` |
| `--seed` | Random seed for reproducibility | 42 |
| `--no-plot` | Skip the per-run plot | False |
| `--no-detailed` | Skip `detailed_steps.csv` | False |
| `--quiet` | Suppress progress bars and summary output | False |

The default model IDs are `gpt-5-nano` for OpenAI, `claude-haiku-4-5-20251001` for
Anthropic, and `gemini-2.5-flash` for Gemini. Real LLM runs require the matching
SDK and API key. The CLI reads `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, or
`GEMINI_API_KEY` (with `GOOGLE_API_KEY` as a fallback for Gemini).

Single and batch simulations run for exactly 365 days by default. Setting `--steps N`
changes the fixed duration to `N` days. To allow an extended run, set `--max-steps`
larger than `--steps` (for example, `--steps 365 --max-steps 1825`). After the
minimum duration, an extended run can stop once daily cases stay at or below 100
for four consecutive weeks.

### Batch Experiments

Run all 8 experimental conditions (2 worlds × 4 configurations) in a separate results directory. Batch runs use the OpenAI provider by default.

```bash
python run_batch.py --results-dir new_runs --skip-analysis
```

Faster/resumable batch runs:

```bash
# Mock runs in a separate results directory
python run_batch.py --mock --jobs 8 --skip-existing --no-detailed \
  --results-dir /tmp/policymaker-mock --skip-analysis

# Real LLM runs: start conservatively, then raise --jobs if rate limits allow
python run_batch.py --runs 10 --steps 365 --jobs 2 --skip-existing \
  --results-dir new_runs --skip-analysis

# Faster real-LLM debugging runs: lower reasoning effort and reuse exact prompts
python run_batch.py --runs 10 --steps 365 --jobs 2 --skip-existing \
  --reasoning-effort minimal --llm-cache .cache/llm_cache.sqlite \
  --results-dir debug_runs --skip-analysis
```

Useful batch options:
- `--jobs N`: Run N independent simulations in parallel. Defaults to a higher local value for `--mock` and 2 for real LLM runs.
- `--skip-existing`: Resume an interrupted batch by skipping completed outputs.
- `--no-detailed`: Skip `detailed_steps.csv` for faster large sweeps when only aggregate analysis is needed.
- `--seed N`: Use seed `N` for every run in the batch (default: 42).
- `--steps N` and `--max-steps N` set the duration and optional extended-run cap as in `main.py`.
- `--providers` selects one or more LLM providers (`openai` by default).
- `--model ID` overrides the model ID for the selected provider. Use a single `--providers` value with this option.
- `--prompt-variants` selects one or more prompt variants (default `original`). The variants match the choices of `main.py --prompt-variant`.
- `--results-dir DIR`: Save runs under `DIR/seed_<seed>/` (default root: `results/`).
- `--reasoning-effort minimal`: Faster real-LLM calls. This changes model behavior.
- `--llm-cache PATH`: Reuse exact prompt responses across reruns. Best for debugging/resuming exact runs; it can reduce stochastic variation.

By default, the batch writes 10 runs per condition in `results/seed_42/`:
- `world1_base_{1-10}`: World 1, Base
- `world1_base_knowledge_{1-10}`: World 1, Knowledge
- `world1_ensemble_{1-10}`: World 1, Ensemble
- `world1_ensemble_knowledge_{1-10}`: World 1, Ensemble + Knowledge
- `world2_base_{1-10}`: World 2, Base
- `world2_base_knowledge_{1-10}`: World 2, Knowledge
- `world2_ensemble_{1-10}`: World 2, Ensemble
- `world2_ensemble_knowledge_{1-10}`: World 2, Ensemble + Knowledge

### Analysis and Visualization

The manuscript figures are preserved in `analysis/figures/`. The plotting scripts
read saved results and write regenerated plots to a separate directory. Figure 1
is supplied as a PNG. To regenerate Figures 2–5 and the single-seed regression reports:

```bash
python analysis/generate_all_plots.py --results-dir ./results/seed_42 --output-dir ./analysis/output
```

The command writes the following files to the output directory:

- Time series of cases and transmission multiplier averaged across runs, used in Figures 2 and 4 (`timeseries_world_{1,2}.png`)
- Cumulative cases, mean transmission multiplier, cumulative forecast error, and policy-effect forecast error, used in Figures 3 and 5 (`cumulative_cases_*`, `avg_reduction_*`, `cumulative_error_*`, and `mae_effect_gap_week_shutdown_only_*`)
- Single-seed regression reports and their input data (`regression_world{1,2}_{prediction,decision}.txt` and `regression_data_world{1,2}.csv`)
- Per-run metrics and the values plotted in Figures 2–5 (`summary_metrics.csv`, `figure_time_series_data.csv`, and `figure_performance_data.csv`)

The other figure scripts use the same `--results-dir` and `--output-dir` options.

| Figures | Script |
|---|---|
| 6, 8 | `analysis/plot_knowledge_timeseries.py` |
| 7, 9, A2, A5 | `analysis/plot_setting_metrics.py` |
| A1 | `analysis/benchmark_vs_llm.py` |
| A3 | `analysis/plot_model_scenarios.py` |
| A4 | `analysis/plot_aggregation_timeseries.py` |
| A6 | `analysis/plot_prompt_sensitivity.py` |
| A7, A8 | `analysis/plot_run_variance_matched.py` |

For another seed, set both `--results-dir` and `--output-dir` to its input and output directories.

Run the following command to regenerate Tables A1 and A2 from the saved logs.

```bash
python analysis/reproduce_regression_tables.py
```

The script pools seeds 42, 0, 1, 2, and 21, uses the first 365 days of each run,
and checks that each world has 9,600 observations on decision days 36 to 365.
It writes `table_a1.tex`, `table_a2.tex`, and `table_regression_estimates.csv` to
`analysis/output/regression_tables/`. The LaTeX tables use `booktabs` and `graphicx`. The CSV
contains estimates in their original units and p-values at full output precision.
This command uses `detailed_steps.csv` and runs without API keys.

### Robustness Figures

The following commands regenerate Figures 6–9 and A2–A6 from the saved seed-42
runs. They use the first 365 days and run without API keys.

```bash
results_dir=results/seed_42
output_dir=analysis/output

# Figures 6 and 8: knowledge time series
python analysis/plot_knowledge_timeseries.py --results-dir "$results_dir" --output-dir "$output_dir" --max-days 365
# Figures 7, 9, A2, and A5: knowledge, memory, and parameter comparisons
python analysis/plot_setting_metrics.py --results-dir "$results_dir" --output-dir "$output_dir" --max-days 365
# Figure A3: model providers
python analysis/plot_model_scenarios.py --results-dir "$results_dir" --output-dir "$output_dir" --max-days 365
# Figure A4: ensemble aggregation
python analysis/plot_aggregation_timeseries.py --results-dir "$results_dir" --output-dir "$output_dir" --max-days 365
# Figure A6: prompt sensitivity
python analysis/plot_prompt_sensitivity.py --results-dir "$results_dir" --output-dir "$output_dir" --max-days 365
```

To run new simulations for the same conditions, use the commands below. These
runs use real APIs and write to `.cache/robustness_runs/seed_42/`. Commands without
`--providers` use OpenAI's default `gpt-5-nano` and its API key. The Claude and
Gemini runs also require the `anthropic` and `google-genai` packages and the
respective API keys.

```bash
robustness_args=(--runs 10 --steps 365 --seed 42 --results-dir .cache/robustness_runs --skip-existing --skip-analysis)

# Figures 6–9 and the GPT-5 nano panel of Figure A3
python run_batch.py "${robustness_args[@]}" --modes world1 world2 --agent-types base \
  --knowledge both --knowledge-types standard misinformation linear

# Figure A2
python run_batch.py "${robustness_args[@]}" --modes world1 --agent-types base \
  --knowledge no --memory-strategies recency error impact

# Claude and Gemini panels of Figure A3
python run_batch.py "${robustness_args[@]}" --modes world1 --agent-types base \
  --knowledge both --knowledge-types standard misinformation linear \
  --providers anthropic --model claude-opus-4-8
python run_batch.py "${robustness_args[@]}" --modes world1 --agent-types base \
  --knowledge both --knowledge-types standard misinformation linear \
  --providers gemini --model gemini-3.5-flash

# Figure A4
python run_batch.py "${robustness_args[@]}" --modes world1 --agent-types ensemble \
  --knowledge both --aggregations mean median trimmed

# Figure A5: vary β₀ and α one at a time in World 1, and k in World 2
python run_batch.py "${robustness_args[@]}" --modes world1 --agent-types base \
  --knowledge no --oat --betas 0.15 0.3 --gov-shutdown-effects 0.6 1.0
python run_batch.py "${robustness_args[@]}" --modes world2 --agent-types base \
  --knowledge no --human-behavior-ks 0 0.0005 0.001

# Figure A6
python run_batch.py "${robustness_args[@]}" --modes world1 --agent-types base \
  --knowledge no --prompt-variants original lakisha jamal no_persona persona_last japanese
```

To plot the new runs, set `results_dir=.cache/robustness_runs/seed_42` and
`output_dir=analysis/output/new_robustness` in the plotting commands above. New
prompt-variant folders use the CLI spelling, such as `world1_base_no_persona_1`.
The prompt-sensitivity plot also recognizes the saved legacy names `nopersona`
and `personalast`.

### Saved Seed-42 Runs

`results/seed_42/` includes additional runs outside the manuscript figure selections:

- Claude Haiku 4.5, Gemini 2.5 Flash, and Gemini 2.5 Pro runs.
- World 2 sweeps of β₀ and α, and World 1 sweeps of `k`.
- World 2 median and trimmed ensemble aggregation runs.

The World 1 model uses `b = 1`, so varying `k` has no effect in that world.


## Project Structure

```
.
├── main.py                    # CLI entry point
├── simulation.py              # SEIR model and simulation engine
├── agent.py                   # Policymaker agent logic
├── memory.py                  # Recency-weighted memory system
├── llm_interface.py           # LLM API interface and prompt templates
├── plot_utils.py              # Visualization utilities
├── run_batch.py               # Batch experiment runner
├── analysis/
│   ├── figures/                        # Manuscript figures and panels
│   ├── benchmark_controls.py           # Control strategies used in Figure A1
│   ├── benchmark_vs_llm.py             # Benchmark comparison (Figure A1)
│   ├── generate_all_plots.py           # Figures 2–5 and single-seed regressions
│   ├── plot_aggregation_timeseries.py  # Aggregation comparison (Figure A4)
│   ├── plot_knowledge_timeseries.py    # Knowledge time series (Figures 6 and 8)
│   ├── plot_model_scenarios.py         # Provider comparison (Figure A3)
│   ├── plot_model_timeseries.py        # Loads and aggregates data for Figure A3
│   ├── plot_prompt_sensitivity.py      # Prompt sensitivity (Figure A6)
│   ├── plot_run_variance_matched.py    # Variation across runs (Figures A7 and A8)
│   ├── plot_setting_metrics.py         # Metrics for Figures 7, 9, A2, and A5
│   ├── reproduce_regression_tables.py  # Pooled regressions (Tables A1 and A2)
│   └── result_paths.py                 # Shared results-directory resolution
├── results/                   # Simulation outputs organized by seed
│   ├── seed_0/
│   ├── seed_1/
│   ├── seed_2/
│   ├── seed_21/
│   └── seed_42/               # Main paper runs (default seed)
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

## Output Format

`steps.csv` stores daily simulation metrics.

| Column | Description |
|--------|-------------|
| `day` | Simulation day (1–365 by default) |
| `is_decision_day` | Boolean flag for scheduled weekly decision points |
| `llm_prediction_with_policy` | Agent's case forecast for the week under the chosen policy |
| `llm_prediction_without_policy` | Agent's case forecast for the week under 0% shutdown |
| `actual_outcome` | Simulated daily reported cases |
| `predicted_effect` | `llm_prediction_without_policy - llm_prediction_with_policy` |
| `actual_with_policy_week` | Seven-day mean of daily cases projected under the chosen policy |
| `actual_without_policy_week` | Seven-day mean of daily cases projected under 0% shutdown, from the same state and with the same noise sequence as `actual_with_policy_week` |
| `actual_effect_week` | `actual_without_policy_week - actual_with_policy_week` |
| `effect_gap_week` | `predicted_effect - actual_effect_week` |
| `effect_gap_week_norm` | `effect_gap_week / actual_without_policy_week` when the denominator exceeds `1e-9` |
| `avg_shutdown_pct` | Business restriction level as a fraction from 0 to 1 |
| `beta_eff` | Effective transmission rate `β₀ × b × g` before daily stochastic noise |

Forecast and weekly policy-effect fields are populated on decision days when the agent makes a forecast.

- `detailed_steps.csv` adds recorded reasoning, retrieved memories, and prompts. Use `--no-detailed` to skip it.
- `settings.json` stores machine-readable settings and `settings.txt` summarizes the run. In older settings for the main experiments, missing or `null` values for `provider` and `model` mean `openai` and `gpt-5-nano`, respectively.
- `outcome_decision.png` is a per-run diagnostic plot. `--no-plot` and batch runs skip it.


## Acknowledgments

Funding information redacted for peer review.

## Citation

Citation information redacted for peer review.

## License

MIT License

## Contact

Contact information redacted for peer review.
