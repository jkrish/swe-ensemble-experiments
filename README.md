# swe-ensemble-experiments

Benchmark scaffolding for SWE-bench Verified focused on the A/B/C/D pipeline.

## Pipeline configs

- `A`: MiniMax executor only (`openrouter_minimax_m25_pure_slm`)
- `B`: Haiku executor only (`openrouter_haiku45_pure_slm`)
- `C`: MiniMax + Haiku review (`openrouter_minimax_m25_haiku_review`)
- `D`: MiniMax + Haiku posthoc scoped retry (`openrouter_minimax_m25_haiku_posthoc_retry_scoped`)

## Repo layout

- `src/coder42/`: runner, agents, reviewer, tracker, report generation
- `configs/`: model + phase + baseline experiment YAML
- `scripts/`: experiment/eval/report helper scripts
- `tests/`: unit tests

## Quick start

```bash
uv sync
export OPENROUTER_API_KEY="sk-or-v1-..."
uv run python scripts/run_experiment.py \
  --config configs/phase_mixed_slice_100_no_astropy_a_d.yaml \
  --output results/runs/example
```

Run the full A/B/C/D matrix on a phase config:

```bash
uv run python scripts/run_experiment.py \
  --config configs/phase_mixed_slice_50_a_b_c_d.yaml \
  --output results/runs/example_abcd
```

Run A and D in parallel:

```bash
OPENROUTER_API_KEY="sk-or-v1-..." \
./scripts/run_a_d_parallel.sh \
  configs/phase_mixed_slice_100_no_astropy_a_d.yaml \
  results/runs/example_parallel \
  configs/models.yaml \
  10
```

## How To Tweak Guidance Prompts

Prompt definitions are centralized in `src/coder42/prompts.py`.

- `SYSTEM_PROMPT_GUIDED`: guided planning/review prompt used by config `C`-style guided flows.
- `REVIEWER_POSTHOC_PROMPT`: posthoc reviewer prompt used by config `D`.
- `REVIEWER_POSTHOC_SCOPED_INSTANCE_TEMPLATE`: scoped reviewer-with-tools template used by config `D` (`posthoc_retry_scoped`).

Standard executor prompt wiring is in `src/coder42/runner.py`:

- `_build_standard_instance_template()` (used by `A` and first attempt in `D`)
- `_build_guided_instance_template()` (used by guided flow)

Config-to-prompt mapping:

- `A` (`openrouter_minimax_m25_pure_slm`): standard prompt, no reviewer.
- `B` (`openrouter_haiku45_pure_slm`): standard prompt, no reviewer.
- `C` (`openrouter_minimax_m25_haiku_review`): guided prompt + reviewer.
- `D` (`openrouter_minimax_m25_haiku_posthoc_retry_scoped`): standard attempt 1, posthoc scoped reviewer, optional retry with hint.

After any prompt change, run a 1-task smoke test before large runs:

```bash
uv run python scripts/run_experiment.py \
  --config configs/phase_a_only_failed4_d.yaml \
  --single-experiment configs/baselines/openrouter_minimax_m25_haiku_posthoc_retry_scoped.yaml \
  --task-workers 1 \
  --output results/runs/smoke_prompt_change \
  --no-resume
```

## Notes

- Generated benchmark artifacts are ignored by default (`results/runs`, `logs`, harness outputs).
- Keep API keys in environment variables only.

## License

MIT
