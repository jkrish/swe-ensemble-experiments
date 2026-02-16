# coder42 — Complete Build Specification

> **Purpose:** This document contains everything Claude Code needs to build the coder42 benchmark system in 3 prompts. No decisions are left ambiguous.

## What Is coder42?

coder42 is a research benchmark that tests whether cheap guidance models (Haiku) can improve small local model (Qwen3-4B) performance on SWE-bench Verified. It forks mini-swe-agent (~100 lines) and adds a plan-review-execute loop where a guidance model reviews the executor model's plan before execution.

**The research question:** What is the minimum information transfer from a smart model to a weak model that maximally improves output quality?

---

## Architecture

```
┌─────────────────────────────────────────────────────┐
│                   OUTER LOOP (max 2)                │
│                                                     │
│  ┌────────────┐    ┌────────────┐                   │
│  │ Executor   │───▶│  Reviewer   │                  │
│  │  (Plan)    │◀───│ (Feedback)  │                  │
│  └────────────┘    └────────────┘                   │
│       │ INNER LOOP (max 3 rounds)                   │
│       ▼                                             │
│  ┌──────────────────────┐                           │
│  │ Plan approved?       │──No──▶ Iterate            │
│  │ confidence >= 0.6    │                           │
│  └──────────┬───────────┘                           │
│             │ Yes                                   │
│             ▼                                       │
│  ┌──────────────────────┐                           │
│  │ Executor writes code │                           │
│  │ (uses bash tools)    │                           │
│  └──────────┬───────────┘                           │
│             ▼                                       │
│  ┌──────────────────────┐                           │
│  │ Run repo tests       │                           │
│  └──────────┬───────────┘                           │
│             │                                       │
│        Pass? ──No──▶ Back to top (with error ctx)   │
│             │                                       │
│             ▼ Yes                                   │
│          ✅ Done                                    │
│                                                     │
│  ESCALATION: If inner loop exhausted (3 rounds,     │
│  confidence still < 0.6) OR outer loop exhausted    │
│  (2 test failures) → restart with escalation model  │
└─────────────────────────────────────────────────────┘
```

---

## Pinned Decisions

| Decision | Value |
|---|---|
| Language | Python 3.12 |
| Package manager | uv |
| Agent scaffold | mini-swe-agent v2 (fork/subclass) |
| Benchmark | SWE-bench Verified (500 tasks, HuggingFace) |
| Executor models | Qwen3-4B via Ollama (primary), optionally Qwen3-8B, Devstral |
| Guidance models | None, self-review, Haiku, Sonnet, Opus, GPT-5 Nano, Gemini Flash |
| Escalation model | Claude Sonnet (`claude-sonnet-4-5-20250929`) |
| Cloud API | Anthropic SDK (`anthropic` python package) |
| Local model API | Ollama REST API via LiteLLM (mini-swe-agent native) |
| Config format | YAML (mini-swe-agent native) |
| Logging | JSONL per-task, one file per experiment run |
| Results output | CSV + Markdown tables + Pareto chart (matplotlib) |
| Max inner loops | 3 (plan-review iterations) |
| Max outer loops | 2 (test-fail-retry iterations) |
| Escalation trigger | confidence < 0.6 after 3 inner rounds, OR 2 failed outer loops |
| Phase 1 task count | 20 tasks |
| Phase 1 configs | 4 (pure SLM, SLM+self-review, SLM+Haiku, pure Sonnet) |

---

## Project Structure

```
coder42/
├── pyproject.toml              # uv project, dependencies
├── README.md                   # Project overview + results
├── docs/
│   ├── SPEC.md                 # THIS FILE
│   └── RESULTS.md              # Auto-generated results report
├── src/
│   └── coder42/
│       ├── __init__.py
│       ├── config.py           # Load experiment YAML configs
│       ├── agent.py            # GuidedAgent — subclass of mini-swe-agent DefaultAgent
│       ├── reviewer.py         # ReviewerModel — calls guidance model for plan review
│       ├── prompts.py          # All prompt templates as string constants
│       ├── tracker.py          # Per-task metrics tracker (cost, loops, routing)
│       ├── runner.py           # Orchestrates: load tasks → run agent → collect results
│       └── report.py           # Generate CSV, markdown tables, Pareto charts
├── configs/
│   ├── phase1.yaml             # 20-task experiment config
│   ├── models.yaml             # All model configs + pricing
│   ├── baselines/
│   │   ├── pure_slm.yaml       # Qwen3-4B, no guidance
│   │   ├── slm_self_review.yaml # Qwen3-4B guides itself
│   │   ├── slm_haiku.yaml      # Qwen3-4B + Haiku guidance
│   │   └── pure_sonnet.yaml    # Sonnet only (ceiling)
│   └── swebench.yaml           # mini-swe-agent SWE-bench config overrides
├── results/
│   └── .gitkeep
├── scripts/
│   ├── run_experiment.py       # CLI entry point
│   ├── select_tasks.py         # Pick Phase 1 task IDs from SWE-bench
│   └── generate_report.py      # Post-run analysis
└── tests/
    ├── test_reviewer.py        # Unit test the review loop
    ├── test_tracker.py         # Unit test metrics collection
    └── test_prompts.py         # Validate prompt formatting
```

---

## Dependencies (pyproject.toml)

```toml
[project]
name = "coder42"
version = "0.1.0"
requires-python = ">=3.12"
dependencies = [
    "mini-swe-agent>=2.0.0",
    "anthropic>=0.40.0",
    "litellm>=1.50.0",
    "datasets>=3.0.0",          # HuggingFace datasets for SWE-bench
    "matplotlib>=3.9.0",
    "pandas>=2.2.0",
    "pyyaml>=6.0",
    "rich>=13.0.0",             # Pretty console output
]

[project.scripts]
coder42 = "scripts.run_experiment:main"
```

---

## Key Interfaces

### 1. GuidedAgent (src/coder42/agent.py)

Subclasses `mini-swe-agent.agents.default.DefaultAgent`. Overrides the `step()` method to inject the plan-review loop.

```python
from minisweagent.agents.default import DefaultAgent
from coder42.reviewer import ReviewerModel
from coder42.tracker import TaskTracker

class GuidedAgent(DefaultAgent):
    """Agent that adds a guidance loop before execution."""
    
    def __init__(self, model, environment, reviewer: ReviewerModel | None = None,
                 tracker: TaskTracker | None = None, **kwargs):
        super().__init__(model, environment, **kwargs)
        self.reviewer = reviewer
        self.tracker = tracker or TaskTracker()
        self.plan_approved = False
        self.inner_loop_count = 0
        self.outer_loop_count = 0
    
    # KEY DESIGN: We don't override the core agent loop.
    # Instead, we modify the SYSTEM PROMPT to include a two-phase workflow:
    #   Phase 1: "Output your PLAN in <plan>...</plan> tags"
    #   Phase 2: "Execute your approved plan"
    # 
    # After each step, we intercept the agent's output:
    #   - If it contains <plan> tags → extract plan, send to reviewer
    #   - If reviewer approves → inject approval into history, let agent continue
    #   - If reviewer rejects → inject feedback into history, agent re-plans
    #
    # This approach keeps mini-swe-agent's linear history intact.
```

**Critical insight:** We don't change mini-swe-agent's loop. We change the *prompts* to make the executor model output plans in structured tags, then intercept and inject reviewer feedback as if it were tool output. The agent's linear history stays clean.

### 2. ReviewerModel (src/coder42/reviewer.py)

```python
from dataclasses import dataclass
import json

@dataclass
class ReviewResult:
    verdict: str          # "approve" | "revise" | "escalate"
    confidence: float     # 0.0 - 1.0
    feedback: str         # max 100 words
    key_hint: str         # max 20 words — the Pareto-optimal nudge
    raw_response: str     # full model response for logging
    input_tokens: int
    output_tokens: int
    cost_usd: float

class ReviewerModel:
    """Calls a guidance model to review the executor's plan."""
    
    def __init__(self, model_name: str, api_config: dict):
        """
        model_name: e.g. "claude-haiku-4-5-20251001", "ollama/qwen3:4b-16k",
                    "claude-sonnet-4-5-20250929"
        api_config: provider-specific config (api_key, base_url, etc.)
        """
        ...
    
    async def review(self, problem_statement: str, repo_name: str, 
                     plan: str, previous_feedback: str | None = None) -> ReviewResult:
        """Send plan to guidance model, get structured feedback."""
        ...
```

### 3. TaskTracker (src/coder42/tracker.py)

```python
@dataclass
class TaskMetrics:
    instance_id: str
    experiment_config: str          # e.g. "slm_haiku"
    executor_model: str
    reviewer_model: str | None
    inner_loops: int                # plan-review iterations
    outer_loops: int                # test-fail-retry iterations
    escalated: bool
    escalation_model: str | None
    resolved: bool                  # did it pass SWE-bench eval?
    
    # Cost breakdown
    executor_input_tokens: int
    executor_output_tokens: int
    executor_cost_usd: float
    reviewer_input_tokens: int
    reviewer_output_tokens: int
    reviewer_cost_usd: float
    escalation_cost_usd: float
    total_cost_usd: float
    
    # Timing
    wall_time_seconds: float
    
    # Quality signals
    reviewer_verdicts: list[str]    # sequence of verdicts per inner loop
    reviewer_confidences: list[float]
    test_results: list[bool]        # per outer loop
    
    # SWE-bench metadata
    difficulty: str                 # "easy" | "medium" | "hard" (from SWE-bench)
    repo: str
```

### 4. Runner (src/coder42/runner.py)

```python
async def run_experiment(
    task_ids: list[str],
    experiment_config: ExperimentConfig,
    output_dir: Path,
) -> list[TaskMetrics]:
    """
    For each task:
    1. Load from SWE-bench Verified via HuggingFace datasets
    2. Set up mini-swe-agent environment (Docker container with repo)
    3. Create GuidedAgent with appropriate executor + reviewer
    4. Run agent on task
    5. Collect patch output
    6. Log TaskMetrics to JSONL
    
    Returns list of metrics for all tasks.
    """
```

---

## Prompt Templates (src/coder42/prompts.py)

### SYSTEM_PROMPT_GUIDED (injected into mini-swe-agent system_template)

```
You are a software engineer solving a GitHub issue. You work in TWO PHASES.

PHASE 1 — PLANNING:
Before writing any code, output your plan inside <plan> tags:
<plan>
1. Which file(s) to modify and why
2. What the root cause of the issue is
3. Your proposed fix (describe the logic change)
4. Edge cases or risks to consider
</plan>

Wait for feedback on your plan before proceeding. If you receive revision
feedback, update your plan and output it again in <plan> tags.

PHASE 2 — EXECUTION:
Once your plan is approved (you'll see "PLAN APPROVED"), implement the fix.
Use bash commands to navigate the repo, edit files, and test your changes.

Your response must contain exactly ONE bash code block with ONE command
(or commands connected with && or ||).
```

### REVIEWER_PROMPT (used by ReviewerModel)

```
You are a senior code reviewer evaluating a plan from a junior developer.

ISSUE:
{problem_statement}

REPO: {repo_name}

PLAN:
{plan}

{previous_feedback_section}

Evaluate on these dimensions:
1. LOCALIZATION: Right file(s) and function(s)?
2. ROOT CAUSE: Addresses actual cause vs symptom?
3. COMPLETENESS: Edge cases, backwards compatibility?
4. RISK: Could break existing functionality?

Respond ONLY with this JSON (no other text):
{{
  "verdict": "approve" | "revise" | "escalate",
  "confidence": 0.0-1.0,
  "feedback": "one paragraph, max 100 words",
  "key_hint": "single most important fix, max 20 words"
}}
```

### FEEDBACK_INJECTION (added to agent history when reviewer gives feedback)

```
PLAN REVIEW FEEDBACK (Round {round}/{max_rounds}):
Verdict: {verdict}
Feedback: {feedback}
Key hint: {key_hint}

Please revise your plan based on this feedback and output it in <plan> tags.
```

### PLAN_APPROVED (added to agent history when reviewer approves)

```
PLAN APPROVED (confidence: {confidence}).
Proceed with implementation. Use bash commands to make the necessary code changes.
```

### TEST_FAILURE_CONTEXT (added when outer loop retries)

```
Your patch did not pass the tests. Here is the error output:

{test_output}

Please create a new plan to fix the issue, taking into account what went wrong.
Output your revised plan in <plan> tags.
```

---

## Model Configuration (configs/models.yaml)

```yaml
models:
  # === EXECUTORS ===
  qwen3-4b:
    provider: ollama
    model_name: "ollama/qwen3:4b-16k"
    api_base: "http://localhost:11434"
    input_cost_per_1m: 0.0
    output_cost_per_1m: 0.0
    max_tokens: 16384
    notes: "Must pre-configure: ollama run qwen3:4b, /set parameter num_ctx 16384, /save qwen3:4b-16k"

  qwen3-8b:
    provider: ollama
    model_name: "ollama/qwen3:8b-16k"
    api_base: "http://localhost:11434"
    input_cost_per_1m: 0.0
    output_cost_per_1m: 0.0
    max_tokens: 16384

  devstral:
    provider: ollama
    model_name: "ollama/devstral:24b"
    api_base: "http://localhost:11434"
    input_cost_per_1m: 0.0
    output_cost_per_1m: 0.0
    max_tokens: 32768

  # === GUIDANCE / REVIEWERS ===
  haiku:
    provider: anthropic
    model_name: "claude-haiku-4-5-20251001"
    input_cost_per_1m: 0.80
    output_cost_per_1m: 4.00
    max_tokens: 8192

  sonnet:
    provider: anthropic
    model_name: "claude-sonnet-4-5-20250929"
    input_cost_per_1m: 3.00
    output_cost_per_1m: 15.00
    max_tokens: 8192

  opus:
    provider: anthropic
    model_name: "claude-opus-4-6"
    input_cost_per_1m: 15.00
    output_cost_per_1m: 75.00
    max_tokens: 8192

  # === ESCALATION ===
  sonnet-escalation:
    provider: anthropic
    model_name: "claude-sonnet-4-5-20250929"
    input_cost_per_1m: 3.00
    output_cost_per_1m: 15.00
    max_tokens: 8192

pricing_notes: |
  Costs are per 1M tokens as of Feb 2026.
  Local models via Ollama are free (electricity only).
  Haiku is the cheapest viable guidance model at $0.80/$4.00.
  Review tasks typically use ~500 input tokens + ~100 output tokens per round.
  Estimated cost per Haiku review: ~$0.0008
```

---

## Experiment Configs

### configs/baselines/slm_haiku.yaml (example)

```yaml
experiment:
  name: "slm_haiku"
  description: "Qwen3-4B executor with Haiku guidance"

executor:
  model: qwen3-4b           # reference to models.yaml
  
reviewer:
  model: haiku               # reference to models.yaml
  enabled: true

escalation:
  model: sonnet-escalation
  enabled: true

loop:
  max_inner_loops: 3         # plan-review rounds
  max_outer_loops: 2         # test-fail-retry rounds
  approval_confidence: 0.6   # minimum confidence to approve
  escalation_confidence: 0.3 # below this → escalate immediately

swebench:
  dataset: "SWE-bench/SWE-bench_Verified"
  split: "test"
  environment: docker        # docker | local
```

### configs/baselines/pure_slm.yaml

```yaml
experiment:
  name: "pure_slm"
  description: "Qwen3-4B with no guidance (baseline floor)"

executor:
  model: qwen3-4b

reviewer:
  enabled: false

escalation:
  enabled: false

loop:
  max_inner_loops: 0
  max_outer_loops: 2

swebench:
  dataset: "SWE-bench/SWE-bench_Verified"
  split: "test"
  environment: docker
```

### configs/baselines/slm_self_review.yaml

```yaml
experiment:
  name: "slm_self_review"
  description: "Qwen3-4B reviews its own plan (free lunch test)"

executor:
  model: qwen3-4b

reviewer:
  model: qwen3-4b            # same model reviews itself
  enabled: true

escalation:
  enabled: false

loop:
  max_inner_loops: 3
  max_outer_loops: 2
  approval_confidence: 0.6
```

### configs/baselines/pure_sonnet.yaml

```yaml
experiment:
  name: "pure_sonnet"
  description: "Pure Sonnet execution (quality ceiling)"

executor:
  model: sonnet

reviewer:
  enabled: false

escalation:
  enabled: false

loop:
  max_inner_loops: 0
  max_outer_loops: 2

swebench:
  dataset: "SWE-bench/SWE-bench_Verified"
  split: "test"
  environment: docker
```

---

## Phase 1 Task Selection (configs/phase1.yaml)

```yaml
phase: 1
description: "20 tasks — proof of concept"

# Selection criteria: 
#   - 8 easy, 8 medium, 4 hard (proportional to full distribution)
#   - Spread across repos (django, sympy, scikit-learn, etc.)
#   - Include tasks where SLM is likely to struggle (multi-file, deep reasoning)

task_ids:
  # Easy (< 15 min for human)
  - "django__django-11099"
  - "django__django-11283"
  - "django__django-11620"
  - "sympy__sympy-13480"
  - "sympy__sympy-13647"
  - "requests__requests-1963"
  - "flask__flask-4045"
  - "pylint__pylint-4551"
  
  # Medium
  - "django__django-12708"
  - "django__django-13230"
  - "django__django-14017"
  - "sympy__sympy-14317"
  - "scikit-learn__scikit-learn-13241"
  - "scikit-learn__scikit-learn-13779"
  - "matplotlib__matplotlib-23913"
  - "astropy__astropy-12907"
  
  # Hard (> 1 hr for human)
  - "django__django-15400"
  - "sympy__sympy-18199"
  - "scikit-learn__scikit-learn-25570"
  - "matplotlib__matplotlib-25332"

configs_to_run:
  - baselines/pure_slm.yaml
  - baselines/slm_self_review.yaml
  - baselines/slm_haiku.yaml
  - baselines/pure_sonnet.yaml

estimated_cost:
  pure_slm: "$0 (local only)"
  slm_self_review: "$0 (local only)"
  slm_haiku: "$5-10 (Haiku reviews + some Sonnet escalation)"
  pure_sonnet: "$10-15 (20 tasks × ~$0.50-0.75)"
  total: "~$15-25"
```

**Note:** Task IDs above are illustrative. The `select_tasks.py` script should validate these exist in SWE-bench Verified and replace any invalid IDs with valid alternatives matching the difficulty distribution.

---

## Integration with mini-swe-agent

### How coder42 hooks into mini-swe-agent

mini-swe-agent's architecture is protocol-based with 3 components:
1. **Agent** — the control loop (what we subclass)
2. **Model** — LLM interface (we use LiteLLM, already supported)
3. **Environment** — execution sandbox (Docker, already supported)

**Our changes:**

```python
# We subclass DefaultAgent to add plan interception
from minisweagent.agents.default import DefaultAgent

class GuidedAgent(DefaultAgent):
    """
    Overrides step() to intercept <plan> tags from the executor model's
    response, send them to the reviewer, and inject feedback.
    """
    
    def step(self) -> list[dict]:
        # 1. Call parent step() — executor model responds
        messages = super().step()
        
        # 2. Check if response contains <plan> tags
        last_response = messages[-1]["content"] if messages else ""
        plan = self._extract_plan(last_response)
        
        if plan and self.reviewer and not self.plan_approved:
            # 3. Send plan to reviewer
            review = self.reviewer.review(
                problem_statement=self._problem_statement,
                repo_name=self._repo_name,
                plan=plan,
                previous_feedback=self._last_feedback,
            )
            
            self.tracker.log_review(review)
            self.inner_loop_count += 1
            
            if review.verdict == "approve" or review.confidence >= self.config.approval_confidence:
                # Inject approval message
                self.plan_approved = True
                approval_msg = PLAN_APPROVED.format(confidence=review.confidence)
                self._inject_message("user", approval_msg)
                
            elif review.verdict == "escalate" or self.inner_loop_count >= self.config.max_inner_loops:
                # Escalate to bigger model
                self.tracker.log_escalation()
                self._escalate()
                
            else:
                # Inject feedback, agent will re-plan
                feedback_msg = FEEDBACK_INJECTION.format(
                    round=self.inner_loop_count,
                    max_rounds=self.config.max_inner_loops,
                    verdict=review.verdict,
                    feedback=review.feedback,
                    key_hint=review.key_hint,
                )
                self._inject_message("user", feedback_msg)
        
        return messages
    
    def _inject_message(self, role: str, content: str):
        """Add a message to mini-swe-agent's linear history."""
        self.messages.append({"role": role, "content": content})
    
    def _extract_plan(self, text: str) -> str | None:
        """Extract content between <plan> and </plan> tags."""
        import re
        match = re.search(r'<plan>(.*?)</plan>', text, re.DOTALL)
        return match.group(1).strip() if match else None
    
    def _escalate(self):
        """Switch executor model to the escalation model."""
        # Replace self.model with the escalation model
        # Reset loop counters
        # Continue with the same task
        ...
```

### Running SWE-bench tasks

mini-swe-agent has built-in SWE-bench support:

```bash
# Run a single task
mini-extra swebench --output results/ --subset verified --split test \
    --filter '^(django__django-11099)$'

# Our wrapper does this programmatically for each task × config
```

The `mini-extra swebench` command:
1. Downloads the task from HuggingFace
2. Spins up a Docker container with the repo at the correct commit
3. Runs the agent
4. Saves the trajectory + patch

We wrap this in our runner to:
- Swap the agent class to GuidedAgent
- Swap the model config per experiment
- Collect our custom metrics alongside the trajectory

### Evaluation

After generating patches, evaluate with SWE-bench's harness:

```bash
python -m swebench.harness.run_evaluation \
    --dataset_name princeton-nlp/SWE-bench_Verified \
    --predictions_path results/predictions.jsonl \
    --max_workers 4 \
    --run_id coder42-phase1-slm-haiku
```

**predictions.jsonl format:**
```json
{"instance_id": "django__django-11099", "model_patch": "diff --git a/..."}
{"instance_id": "django__django-11283", "model_patch": "diff --git a/..."}
```

---

## Output Formats

### Per-task JSONL log (results/{run_id}/metrics.jsonl)

One JSON object per line, one per task:
```json
{
    "instance_id": "django__django-11099",
    "experiment_config": "slm_haiku",
    "executor_model": "ollama/qwen3:4b-16k",
    "reviewer_model": "claude-haiku-4-5-20251001",
    "inner_loops": 2,
    "outer_loops": 1,
    "escalated": false,
    "resolved": true,
    "total_cost_usd": 0.0016,
    "reviewer_cost_usd": 0.0016,
    "executor_cost_usd": 0.0,
    "wall_time_seconds": 127.3,
    "reviewer_verdicts": ["revise", "approve"],
    "reviewer_confidences": [0.4, 0.8],
    "difficulty": "easy",
    "repo": "django/django"
}
```

### Summary CSV (results/{run_id}/summary.csv)

```csv
config,resolved,total,pct_resolved,avg_cost,median_cost,avg_inner_loops,escalation_rate,avg_wall_time
pure_slm,4,20,20.0,0.0,0.0,0.0,0.0,89.2
slm_self_review,6,20,30.0,0.0,0.0,1.8,0.0,134.5
slm_haiku,11,20,55.0,0.12,0.002,2.1,0.15,156.3
pure_sonnet,14,20,70.0,0.52,0.48,0.0,0.0,201.7
```

### Pareto Chart (results/{run_id}/pareto.png)

Matplotlib scatter plot:
- X axis: Average cost per task ($)
- Y axis: % Resolved
- Each point: one experiment config, labeled
- Line connecting Pareto-optimal points
- Title: "coder42 Phase 1: Cost vs Quality on SWE-bench Verified (n=20)"

---

## Claude Code 3-Shot Plan

### Prompt 1: "Set up the project and implement the core agent"

Expected output:
- `pyproject.toml` with all dependencies
- Full project structure created
- `src/coder42/agent.py` — GuidedAgent subclass
- `src/coder42/reviewer.py` — ReviewerModel
- `src/coder42/prompts.py` — all prompt templates
- `src/coder42/tracker.py` — TaskTracker and TaskMetrics
- `src/coder42/config.py` — YAML config loader
- All config YAML files in `configs/`
- Unit tests for reviewer and tracker
- README.md with setup instructions

### Prompt 2: "Implement the experiment runner and SWE-bench integration"

Expected output:
- `src/coder42/runner.py` — experiment orchestration
- `scripts/run_experiment.py` — CLI entry point
- `scripts/select_tasks.py` — task selection/validation
- Integration with mini-swe-agent's swebench runner
- Proper patch collection in predictions.jsonl format
- JSONL logging per task
- Error handling and resume capability

### Prompt 3: "Implement reporting and run Phase 1"

Expected output:
- `src/coder42/report.py` — generate all output formats
- `scripts/generate_report.py` — post-run analysis CLI
- Pareto chart generation
- Summary CSV generation
- Results markdown generation
- Instructions for running the full Phase 1 experiment
- docs/RESULTS.md template

---

## Environment Prerequisites

Before running Claude Code, ensure:

1. **Ollama installed** with Qwen3-4B configured:
   ```bash
   ollama run qwen3:4b
   >>> /set parameter num_ctx 16384
   >>> /save qwen3:4b-16k
   >>> /bye
   ```

2. **Docker installed** (for SWE-bench sandboxed execution)

3. **API keys set:**
   ```bash
   export ANTHROPIC_API_KEY="sk-ant-..."
   ```

4. **x86_64 machine** (M-series Mac works with `--namespace ''` flag for SWE-bench Docker, but experimental)

5. **Storage:** ~120GB free for SWE-bench Docker images

6. **uv installed:** `curl -LsSf https://astral.sh/uv/install.sh | sh`
