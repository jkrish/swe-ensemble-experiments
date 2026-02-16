# coder42 — Architecture

## Core Insight

SWE-bench agents are expensive because the LLM does EVERYTHING — exploration, planning, coding, debugging. coder42 splits this: a cheap local model does the heavy lifting (exploration + coding), while a cheap cloud model provides surgical guidance on the plan.

**The Pareto hypothesis:** $0.001 of Haiku review can shift a 4B model's output distribution from ~20% to ~50% resolve rate on SWE-bench, without approaching Sonnet's $0.50/task cost.

## System Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                        coder42 Runner                          │
│  Loads tasks from SWE-bench Verified, runs each through the    │
│  GuidedAgent, collects metrics, generates reports              │
├─────────────────────────────────────────────────────────────────┤
│                                                                │
│  For each task:                                                │
│                                                                │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │              mini-swe-agent Environment                  │  │
│  │  Docker container with repo @ specific commit            │  │
│  │  Tools: bash only (grep, find, cat, sed, patch, etc.)    │  │
│  └──────────────┬───────────────────────────────────────────┘  │
│                 │                                              │
│  ┌──────────────▼───────────────────────────────────────────┐  │
│  │              GuidedAgent (our subclass)                   │  │
│  │                                                          │  │
│  │  Executor Model ──────── Reviewer Model                  │  │
│  │  (Qwen3-4B local)       (Haiku cloud)                    │  │
│  │       │                      │                           │  │
│  │       │   <plan> tags ──────▶│                            │  │
│  │       │◀───── feedback ──────│                            │  │
│  │       │                                                  │  │
│  │       ▼                                                  │  │
│  │  Writes code via bash                                    │  │
│  │       │                                                  │  │
│  │       ▼                                                  │  │
│  │  Tests run in container                                  │  │
│  └──────────────────────────────────────────────────────────┘  │
│                 │                                              │
│                 ▼                                              │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │              TaskTracker                                  │  │
│  │  Logs: cost, loops, verdicts, timing → JSONL             │  │
│  └──────────────────────────────────────────────────────────┘  │
│                                                                │
├─────────────────────────────────────────────────────────────────┤
│                        Report Generator                        │
│  CSV summaries, Pareto charts, markdown tables                 │
└─────────────────────────────────────────────────────────────────┘
```

## Why mini-swe-agent?

| Feature | mini-swe-agent | SWE-agent (full) | Build from scratch |
|---|---|---|---|
| Lines of code | ~100 | ~10,000 | ~500+ |
| SWE-bench score | >74% (with good model) | ~similar | unknown |
| Hackability | ⭐⭐⭐ | ⭐ | ⭐⭐⭐ |
| Custom agent class | Subclass DefaultAgent | Complex YAML config | Full control |
| Tools | bash only | Custom tool bundles | Must build |
| Docker support | Built-in | Built-in | Must build |
| SWE-bench integration | `mini-extra swebench` | Built-in | Must build |
| History format | Linear (great for debugging) | Complex | Your choice |
| Model support | LiteLLM (75+ providers) | LiteLLM | Must integrate |

mini-swe-agent is the right choice because:
1. It's simple enough to understand and modify in a day
2. It already has SWE-bench + Docker integration
3. Results are directly comparable to published mini-swe-agent numbers
4. The protocol-based design lets us swap components cleanly

## Data Flow

```
HuggingFace                    Ollama                Anthropic API
(SWE-bench Verified)      (Qwen3-4B local)          (Haiku/Sonnet)
       │                        │                        │
       ▼                        │                        │
  ┌─────────┐                   │                        │
  │ Load    │                   │                        │
  │ task    │                   │                        │
  └────┬────┘                   │                        │
       │ problem_statement      │                        │
       │ + repo @ commit        │                        │
       ▼                        │                        │
  ┌─────────┐  system_prompt    │                        │
  │ Docker  │─────────────────▶ │                        │
  │ env     │                   │                        │
  └────┬────┘                   │                        │
       │                        ▼                        │
       │                  ┌───────────┐                  │
       │                  │ Executor  │                  │
       │  bash output ◀── │ explores  │                  │
       │  ──────────────▶ │ repo,     │                  │
       │                  │ outputs   │                  │
       │                  │ <plan>    │                  │
       │                  └─────┬─────┘                  │
       │                        │ plan text              │
       │                        ▼                        │
       │                  ┌───────────┐   review req     │
       │                  │ Agent     │────────────────▶ │
       │                  │ intercept │                  │
       │                  │ <plan>    │◀────────────────  │
       │                  └─────┬─────┘   ReviewResult   │
       │                        │                        │
       │                        │ inject feedback        │
       │                        │ or approval            │
       │                        ▼                        │
       │                  ┌───────────┐                  │
       │  bash cmds ◀──── │ Executor  │                  │
       │  ──────────────▶ │ writes    │                  │
       │                  │ code      │                  │
       │                  └─────┬─────┘                  │
       │                        │                        │
       │                        ▼                        │
       │                  ┌───────────┐                  │
       │  test output ◀── │ Run tests │                  │
       │                  └─────┬─────┘                  │
       │                        │                        │
       │                        ▼                        │
       │                  ┌───────────┐                  │
       │                  │ Collect   │                  │
       │                  │ patch +   │                  │
       │                  │ metrics   │──▶ JSONL + predictions.jsonl
       │                  └───────────┘
       │
       ▼
  SWE-bench eval harness (post-hoc)
  → pass/fail per task
```

## Experiment Matrix

```
                     GUIDANCE MODEL (reviewer)
                     │
                     │  None    Self    Haiku    Sonnet   Opus
                     │  ($0)    ($0)   ($0.001) ($0.01)  ($0.05)
EXECUTOR             │
MODEL                │
─────────────────────┼──────────────────────────────────────────
Qwen3-4B (free)      │  [A]     [B]     [C]      [D]      [E]
                     │  floor   free    SWEET    dim.ret? overkill?
                     │         lunch?   SPOT?
─────────────────────┼──────────────────────────────────────────
Qwen3-8B (free)      │  [F]     [G]     [H]      [I]      [J]
                     │
─────────────────────┼──────────────────────────────────────────
Devstral 24B (free)  │  [K]     [L]     [M]      [N]      [O]
                     │

CEILING: Pure Sonnet [P] — no guidance, Sonnet does everything

Phase 1 tests: A, B, C, P (cheapest proof of concept)
Phase 2 adds: D, E, F, H, K (map the Pareto frontier)
Phase 3: full 500 tasks on winning configs
```

## Key Design Decisions

### Why intercept <plan> tags instead of modifying mini-swe-agent's loop?

mini-swe-agent's power comes from its simplicity — a linear message history that's easy to debug and fine-tune on. If we modified the loop, we'd break compatibility with:
- Trajectory analysis tools
- SWE-bench evaluation
- Published baselines

Instead, we keep the loop identical and just:
1. Change the system prompt to ask for plans in tags
2. After each step, check if the response has `<plan>` tags
3. If yes, call the reviewer and inject feedback as a synthetic "user" message
4. The agent sees this feedback and re-plans naturally

This means our trajectories are still valid mini-swe-agent trajectories — the reviewer interaction is just part of the message history.

### Why separate executor and reviewer models?

The insight: **review is a fundamentally different task than execution.**

- **Execution** requires: tool calling, file editing, multi-step reasoning, long context
- **Review** requires: judgment, pattern matching, domain knowledge

A 4B model is bad at review (can't see what it doesn't know) but decent at execution (can follow instructions, write code). Haiku is great at review (sees the bigger picture) but expensive for execution (thousands of tokens of tool calls).

By splitting the roles, each model does what it's best at.

### Why not just use a router?

A router makes a single binary decision: local or cloud. coder42's guidance loop is better because:

1. **Both models contribute to every task** — the SLM does work, Haiku improves it
2. **The SLM learns from feedback** — each revision round makes the plan better
3. **Costs are predictable** — review is always cheap, escalation is rare
4. **No classification error** — a router might misclassify a hard task as easy; guidance catches mistakes during planning
