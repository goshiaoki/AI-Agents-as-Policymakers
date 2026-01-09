# AI Agents as Policymakers in Simulated Epidemics

A simulation framework for studying how Large Language Model (LLM)-based generative AI agents make policy decisions during epidemic outbreaks.

**Authors:** Goshi Aoki and Navid Ghaffarzadegan  
**Affiliation:** Department of Industrial and Systems Engineering, Virginia Tech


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
| Ensemble | 10 | No | Decisions averaged across 10 independent agent instances |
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
- `b`: Behavioral modifier (1 in World 1; `1/(1 + kC_{t-1})` in World 2, k = 5×10⁻⁴)
- `ε`: Daily stochastic noise ~ Uniform(0.5, 1.5)

### Model Parameters

| Parameter | Symbol | Value |
|-----------|--------|-------|
| Population size | N | 10⁶ |
| Initial infected | I₀ | 1 |
| Baseline transmission rate | β₀ | 0.2 day⁻¹ |
| Latent period | L | 4 days |
| Infectious period | D | 10 days |
| Government decision effect | α | 0.8 |
| Human behavior sensitivity | k | 5 × 10⁻⁴ |

## Installation

```bash
# Clone the repository
git clone https://github.com/goshiaoki/AI-Agents-as-Policymakers.git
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

### Command Line Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `--steps` | Simulation days | 365 |
| `--memory` | Memory entries to retrieve | 5 |
| `--population` | Total population size | 10⁶ |
| `--real-llm` | Use real LLM (GPT-5 nano) instead of MockLLM | False |
| `--num-llm` | Number of LLM inferences per decision | 1 |
| `--behavior-mode` | World model (`world1` or `world2`) | world2 |
| `--decision-start-week` | Week to start agent decisions | 6 |
| `--human-behavior-k` | Human behavior sensitivity coefficient | 0.0005 |
| `--add-knowledge` | Include knowledge intervention | False |
| `--output` | Output folder | auto-generated |
| `--seed` | Random seed for reproducibility | 42 |
| `--temperature` | LLM temperature | 1.0 |

### Batch Experiments

Run all 8 experimental conditions (2 worlds × 4 configurations):

```bash
python run_batch.py
```

This executes 10 independent simulation runs for each condition:
- `world1_base_{1-10}`: World 1, Base
- `world1_base_knowledge_{1-10}`: World 1, Knowledge
- `world1_ensemble_{1-10}`: World 1, Ensemble
- `world1_ensemble_knowledge_{1-10}`: World 1, Ensemble + Knowledge
- `world2_base_{1-10}`: World 2, Base
- `world2_base_knowledge_{1-10}`: World 2, Knowledge
- `world2_ensemble_{1-10}`: World 2, Ensemble
- `world2_ensemble_knowledge_{1-10}`: World 2, Ensemble + Knowledge

### Analysis and Visualization

Generate publication-quality figures and regression analysis:

```bash
python analysis/generate_all_plots.py --results-dir ./results --output-dir ./analysis/output
```

**Generated Outputs:**
- Time series plots (cases + reduction in transmission)
- Performance comparison plots (cumulative cases, prediction error, reduction in transmission)
- Regression analysis reports (prediction models, decision models)
- Summary statistics CSV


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
│   └── generate_all_plots.py  # Publication figure and regression generator
├── results/                   # Simulation outputs (generated)
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

## Output Format

Each simulation run saves:

- `steps.csv`: Daily simulation metrics
  - `day`: Simulation day (1-365)
  - `is_decision_day`: Boolean indicating weekly decision points
  - `llm_prediction_with_policy`: Agent's case prediction under chosen policy
  - `actual_outcome`: Realized cases
  - `avg_shutdown_pct`: Business restriction level (0-1)
  - `beta_eff`: Effective transmission rate

- `settings.json`: Complete simulation configuration


## Acknowledgments

This research is partially funded by the US National Science Foundation, Division of Mathematical Sciences and Division of Social and Economic Sciences, Award 2229819.

## Citation

If you use this code or framework in your research, please cite:

```bibtex
@misc{aoki2026ai,
  title={AI Agents as Policymakers in Simulated Epidemics},
  author={Goshi Aoki and Navid Ghaffarzadegan},
  year={2026},
  eprint={2601.04245},
  archivePrefix={arXiv},
  primaryClass={cs.MA},
  url={https://arxiv.org/abs/2601.04245}
}
```

**Paper**: [arXiv:2601.04245](https://arxiv.org/abs/2601.04245)

## License

MIT License

## Contact

- **Corresponding Author**: Navid Ghaffarzadegan (navidg@vt.edu)
- **Repository**: https://github.com/goshiaoki/AI-Agents-as-Policymakers