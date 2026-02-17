"""Config loading for model and experiment YAML files."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(slots=True)
class ModelSpec:
    name: str
    provider: str
    model_name: str
    input_cost_per_1m: float
    output_cost_per_1m: float
    max_tokens: int
    api_base: str | None = None
    notes: str | None = None


@dataclass(slots=True)
class ModelsConfig:
    models: dict[str, ModelSpec]
    pricing_notes: str | None = None


@dataclass(slots=True)
class ExperimentMeta:
    name: str
    description: str
    prompt_profile: str = "standard"


@dataclass(slots=True)
class ExecutorConfig:
    model: str


@dataclass(slots=True)
class ReviewerConfig:
    enabled: bool
    model: str | None = None


@dataclass(slots=True)
class EscalationConfig:
    enabled: bool
    model: str | None = None


@dataclass(slots=True)
class LoopConfig:
    max_inner_loops: int
    max_outer_loops: int
    approval_confidence: float = 0.6
    escalation_confidence: float = 0.3


@dataclass(slots=True)
class SwebenchConfig:
    dataset: str
    split: str
    environment: str = "docker"


@dataclass(slots=True)
class RuntimeConfig:
    step_limit: int = 30
    task_workers: int = 1
    task_timeout_seconds: int = 900
    model_timeout_seconds: int = 120
    model_max_retries: int = 4
    retry_backoff_seconds: int = 2


@dataclass(slots=True)
class ExperimentConfig:
    experiment: ExperimentMeta
    executor: ExecutorConfig
    reviewer: ReviewerConfig
    escalation: EscalationConfig
    loop: LoopConfig
    swebench: SwebenchConfig
    runtime: RuntimeConfig


def _read_yaml(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_models_config(path: str | Path) -> ModelsConfig:
    data = _read_yaml(path)
    models_raw = data.get("models", {})
    models: dict[str, ModelSpec] = {}
    for name, entry in models_raw.items():
        models[name] = ModelSpec(
            name=name,
            provider=entry["provider"],
            model_name=entry["model_name"],
            input_cost_per_1m=float(entry.get("input_cost_per_1m", 0.0)),
            output_cost_per_1m=float(entry.get("output_cost_per_1m", 0.0)),
            max_tokens=int(entry.get("max_tokens", 8192)),
            api_base=entry.get("api_base"),
            notes=entry.get("notes"),
        )
    return ModelsConfig(models=models, pricing_notes=data.get("pricing_notes"))


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    data = _read_yaml(path)
    return ExperimentConfig(
        experiment=ExperimentMeta(
            name=data["experiment"]["name"],
            description=data["experiment"]["description"],
            prompt_profile=data["experiment"].get("prompt_profile", "standard"),
        ),
        executor=ExecutorConfig(model=data["executor"]["model"]),
        reviewer=ReviewerConfig(
            enabled=bool(data.get("reviewer", {}).get("enabled", False)),
            model=data.get("reviewer", {}).get("model"),
        ),
        escalation=EscalationConfig(
            enabled=bool(data.get("escalation", {}).get("enabled", False)),
            model=data.get("escalation", {}).get("model"),
        ),
        loop=LoopConfig(
            max_inner_loops=int(data.get("loop", {}).get("max_inner_loops", 0)),
            max_outer_loops=int(data.get("loop", {}).get("max_outer_loops", 1)),
            approval_confidence=float(data.get("loop", {}).get("approval_confidence", 0.6)),
            escalation_confidence=float(data.get("loop", {}).get("escalation_confidence", 0.3)),
        ),
        swebench=SwebenchConfig(
            dataset=data.get("swebench", {}).get("dataset", "SWE-bench/SWE-bench_Verified"),
            split=data.get("swebench", {}).get("split", "test"),
            environment=data.get("swebench", {}).get("environment", "docker"),
        ),
        runtime=RuntimeConfig(
            step_limit=int(data.get("runtime", {}).get("step_limit", 30)),
            task_workers=max(1, int(data.get("runtime", {}).get("task_workers", 1))),
            task_timeout_seconds=int(data.get("runtime", {}).get("task_timeout_seconds", 900)),
            model_timeout_seconds=int(data.get("runtime", {}).get("model_timeout_seconds", 120)),
            model_max_retries=int(data.get("runtime", {}).get("model_max_retries", 4)),
            retry_backoff_seconds=int(data.get("runtime", {}).get("retry_backoff_seconds", 2)),
        ),
    )


def load_phase_config(path: str | Path) -> dict:
    return _read_yaml(path)
