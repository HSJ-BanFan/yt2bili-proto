"""Lightweight call and latency ledger for measuring and controlling LLM economy."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class LLMCallTracker:
    """Lightweight call & latency ledger for measuring and controlling LLM economy."""

    calls: list[dict[str, Any]] = field(default_factory=list)

    def record(
        self,
        *,
        tier: str,
        stage: str,
        model: str,
        cue_count: int,
        latency_s: float,
        prompt_chars: int,
        response_chars: int,
        ok: bool,
    ) -> None:
        self.calls.append(
            {
                "tier": tier,
                "stage": stage,
                "model": model,
                "cue_count": cue_count,
                "latency_s": round(latency_s, 2),
                "prompt_chars": prompt_chars,
                "response_chars": response_chars,
                "ok": ok,
            }
        )

    def summary(self) -> dict[str, Any]:
        by_tier: dict[str, int] = {}
        by_stage: dict[str, int] = {}
        by_model: dict[str, int] = {}
        for c in self.calls:
            by_tier[c["tier"]] = by_tier.get(c["tier"], 0) + 1
            by_stage[c["stage"]] = by_stage.get(c["stage"], 0) + 1
            by_model[c["model"]] = by_model.get(c["model"], 0) + 1
        return {
            "total_calls": len(self.calls),
            "by_tier": by_tier,
            "by_stage": by_stage,
            "by_model": by_model,
            "total_latency_s": round(sum(c["latency_s"] for c in self.calls), 2),
            "total_prompt_chars": sum(c["prompt_chars"] for c in self.calls),
            "total_response_chars": sum(c["response_chars"] for c in self.calls),
            "calls": self.calls,
        }
