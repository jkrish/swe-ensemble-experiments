# coder42

Pareto-optimal LLM collaboration benchmark for coding agents on SWE-bench Verified.

## Idea

coder42 separates responsibilities:
- A cheap/local **executor** model explores code and writes patches.
- A cheap/cloud **reviewer** model evaluates plans and gives minimal high-value guidance.

This implements a plan-review-execute loop with optional escalation to a stronger model.

## Project Layout

- `src/coder42/` core package (agent, reviewer, tracker, runner, report, config)
- `configs/` model + experiment YAML files
- `scripts/` run/select/report CLIs
- `tests/` unit tests for prompt/reviewer/tracker behavior

## Quick Start

```bash
uv sync
export ANTHROPIC_API_KEY="sk-ant-..."
python scripts/run_experiment.py --config configs/phase1.yaml --output results/phase1
python scripts/generate_report.py --input results/phase1 --output docs/RESULTS.md
```

Run a local Ollama baseline on one SWE-bench task using mini-swe-agent's built-in SWE-bench prompts:

```bash
python scripts/run_local_ollama_baseline.py \
  --task-id django__django-11099 \
  --output results/local_ollama_one
```

## Existing Design Docs

- `SPEC.md`
- `ARCHITECTURE.md`

## License

MIT
