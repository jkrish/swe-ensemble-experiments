"""Reviewer model adapter for plan assessment."""

from __future__ import annotations

from dataclasses import dataclass
import json
import re

from coder42.prompts import REVIEWER_PROMPT

try:
    import anthropic
except Exception:  # pragma: no cover
    anthropic = None

try:
    from litellm import completion
except Exception:  # pragma: no cover
    completion = None


@dataclass(slots=True)
class ReviewResult:
    verdict: str
    confidence: float
    feedback: str
    key_hint: str
    raw_response: str
    input_tokens: int
    output_tokens: int
    cost_usd: float


class ReviewerModel:
    """Calls a guidance model to review executor plans."""

    def __init__(self, model_name: str, api_config: dict, input_cost_per_1m: float = 0.0, output_cost_per_1m: float = 0.0):
        self.model_name = model_name
        self.api_config = api_config
        self.input_cost_per_1m = float(input_cost_per_1m)
        self.output_cost_per_1m = float(output_cost_per_1m)
        self.provider = api_config.get("provider", "anthropic")

    async def review(
        self,
        problem_statement: str,
        repo_name: str,
        plan: str,
        previous_feedback: str | None = None,
    ) -> ReviewResult:
        previous_feedback_section = ""
        if previous_feedback:
            previous_feedback_section = f"PREVIOUS FEEDBACK:\n{previous_feedback}"

        prompt = REVIEWER_PROMPT.format(
            problem_statement=problem_statement,
            repo_name=repo_name,
            plan=plan,
            previous_feedback_section=previous_feedback_section,
        )

        raw, in_tokens, out_tokens = await self._invoke(prompt)
        parsed = self.parse_review_response(raw)
        cost = (in_tokens / 1_000_000) * self.input_cost_per_1m + (out_tokens / 1_000_000) * self.output_cost_per_1m
        return ReviewResult(
            verdict=parsed["verdict"],
            confidence=float(parsed["confidence"]),
            feedback=parsed["feedback"],
            key_hint=parsed["key_hint"],
            raw_response=raw,
            input_tokens=in_tokens,
            output_tokens=out_tokens,
            cost_usd=cost,
        )

    async def _invoke(self, prompt: str) -> tuple[str, int, int]:
        if self.provider == "anthropic":
            if anthropic is None:
                raise RuntimeError("anthropic package is not installed")
            client = anthropic.AsyncAnthropic(api_key=self.api_config.get("api_key"))
            response = await client.messages.create(
                model=self.model_name,
                max_tokens=int(self.api_config.get("max_tokens", 1024)),
                messages=[{"role": "user", "content": prompt}],
            )
            text_blocks = [b.text for b in response.content if getattr(b, "type", "") == "text"]
            text = "\n".join(text_blocks).strip()
            usage = getattr(response, "usage", None)
            in_tokens = int(getattr(usage, "input_tokens", 0) or 0)
            out_tokens = int(getattr(usage, "output_tokens", 0) or 0)
            return text, in_tokens, out_tokens

        if completion is None:
            raise RuntimeError("litellm is not installed")

        kwargs = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": int(self.api_config.get("max_tokens", 1024)),
        }
        if self.api_config.get("api_base"):
            kwargs["api_base"] = self.api_config["api_base"]
        response = completion(**kwargs)
        choice = response["choices"][0]["message"]["content"]
        usage = response.get("usage", {})
        return choice.strip(), int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))

    @staticmethod
    def parse_review_response(text: str) -> dict:
        candidate = text.strip()

        def _try_load(s: str) -> dict | None:
            try:
                return json.loads(s)
            except json.JSONDecodeError:
                return None

        parsed = _try_load(candidate)
        if parsed is None:
            match = re.search(r"\{.*\}", candidate, flags=re.DOTALL)
            if not match:
                return {
                    "verdict": "revise",
                    "confidence": 0.0,
                    "feedback": "Reviewer response was not valid JSON; revise with a concrete plan.",
                    "key_hint": "Return strict JSON response.",
                }
            json_block = match.group(0)
            parsed = _try_load(json_block)
            if parsed is None:
                # Some local models emit invalid escapes like \A, \Z, \w in JSON strings.
                repaired = re.sub(r"(?<!\\)\\([A-Za-z])", r"\\\\\1", json_block)
                parsed = _try_load(repaired)
            if parsed is None:
                return {
                    "verdict": "revise",
                    "confidence": 0.0,
                    "feedback": "Reviewer response had malformed JSON; revise with a clearer plan.",
                    "key_hint": "Use exact JSON schema.",
                }

        verdict = str(parsed.get("verdict", "revise")).lower()
        if verdict not in {"approve", "revise", "escalate"}:
            verdict = "revise"
        confidence = float(parsed.get("confidence", 0.0))
        confidence = max(0.0, min(1.0, confidence))
        feedback = str(parsed.get("feedback", "Please revise the plan.")).strip()
        key_hint = str(parsed.get("key_hint", "Clarify root cause.")).strip()
        return {
            "verdict": verdict,
            "confidence": confidence,
            "feedback": feedback,
            "key_hint": key_hint,
        }
