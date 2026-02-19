# swe-ensemble-experiments

Cost/performance experiments on SWE-bench Verified, focused on whether
low-cost model ensembles can outperform single-model execution for practical
software issue resolution.

## Hypothesis

In mature repositories with strong tests, a cheap two-stage ensemble can beat
single-model execution on cost-adjusted outcomes:

- Run two low-cost strategies (`A` and `D`) on the same issue.
- Use test outcomes to pick the best patch.
- Escalate only unresolved cases to a more expensive frontier model.

The central claim is that review/retry does not just improve average quality,
it changes *which tasks* get solved, creating useful diversity across cheap
attempts.

## Initial Results (Mixed 100, strict)

Source: `results/runs/mixed100_no_astropy_abd_strict_20260219_1/final_report_mixed100_no_astropy_abd_strict_20260219_1.md`

- `A` (MiniMax executor only): `39%` resolved at `$0.0198` avg cost/task.
- `D` (MiniMax + Haiku scoped posthoc retry): `41%` resolved at `$0.0551`.
- `A∪D` (run both, keep best patch): `48%` resolved at `$0.0749`.
- `B` (Haiku executor only): `25%` resolved at `$0.0705`.

Observed overlap supports the diversity hypothesis:

- `A∩D = 32`
- `A-only = 6`
- `D-only = 7`

Interpretation: `A` is best on pure cost efficiency, `D` adds modest raw lift,
and running both gives the strongest low-cost frontier in this slice.

## Pipeline configs

- `A`: MiniMax executor only (`openrouter_minimax_m25_pure_slm`)
- `B`: Haiku executor only (`openrouter_haiku45_pure_slm`)
- `C`: MiniMax + Haiku review (`openrouter_minimax_m25_haiku_review`)
- `D`: MiniMax + Haiku posthoc scoped retry (`openrouter_minimax_m25_haiku_posthoc_retry_scoped`)

`Scoped posthoc retry` means: after an initial patch is generated, a reviewer
model inspects only the candidate diff and targeted code context, returns
focused feedback, and the executor gets one constrained retry using that
feedback.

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

## Future Directions

- Test whether a local `~3B` executor plus a stronger reviewer can beat larger
  open models on cost-per-resolved issue.
- Add a new first-stage ensemble variant where the `3B` model attempts a cheap
  first pass, then escalates to `A`/`D`/frontier only when needed.
- Evaluate role specialization explicitly: weak executor + strong reviewer
  versus strong executor alone.
- Investigate improving small-model tool use via constrained action formats,
  deterministic tool-call adapters, and trajectory-based fine-tuning (e.g.
  Gemma function-calling variants).

## License

MIT
