"""LLM-backed context candidate judging."""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any

from contextops.core.models import AttentionRole, ContextCandidate, ContextQuery
from contextops.llm.base import LLMClient


@dataclass(frozen=True)
class ContextJudgment:
    """LLM judgment for one candidate in one task."""

    source_id: str
    relevance: float
    task_importance: float
    recommended_attention_role: AttentionRole
    should_include: bool
    reason: str


class LLMContextJudge:
    """Uses an LLM to judge candidate usefulness for the current task."""

    def __init__(self, client: LLMClient) -> None:
        self.client = client

    def judge(self, query: ContextQuery, candidate: ContextCandidate) -> ContextJudgment:
        response = self.client.complete(self._prompt(query, candidate))
        payload = self._parse_json(response)

        return ContextJudgment(
            source_id=str(payload.get("source_id", candidate.source.id)),
            relevance=self._score(payload.get("relevance", 0.0), "relevance"),
            task_importance=self._score(
                payload.get("task_importance", 0.0),
                "task_importance",
            ),
            recommended_attention_role=self._attention_role(
                payload.get("recommended_attention_role"),
            ),
            should_include=bool(payload.get("should_include", False)),
            reason=str(payload.get("reason", "")),
        )

    def _prompt(self, query: ContextQuery, candidate: ContextCandidate) -> str:
        metadata = candidate.metadata
        return (
            "You are a context candidate judge for an AI agent.\n"
            "Decide whether this context source should enter the model context window.\n"
            "Return strict JSON with keys: source_id, relevance, task_importance, "
            "recommended_attention_role, should_include, reason.\n"
            "Scores must be floats from 0.0 to 1.0. recommended_attention_role must be "
            "front_anchor, middle_support, or back_anchor.\n\n"
            f"Task: {query.task}\n"
            f"Source ID: {candidate.source.id}\n"
            f"Source type: {metadata.type.value}\n"
            f"Scope: {metadata.scope.value}\n"
            f"Category: {metadata.category}\n"
            f"Base importance: {metadata.base_importance}\n"
            f"Content: {candidate.source.content}"
        )

    def _parse_json(self, response: str) -> dict[str, Any]:
        try:
            parsed = json.loads(response)
        except json.JSONDecodeError as exc:
            raise ValueError("LLM context judgment response was not valid JSON") from exc
        if not isinstance(parsed, dict):
            raise ValueError("LLM context judgment response must be a JSON object")
        return parsed

    def _score(self, value: Any, field_name: str) -> float:
        try:
            score = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{field_name} must be a float") from exc
        if not 0.0 <= score <= 1.0:
            raise ValueError(f"{field_name} must be between 0.0 and 1.0")
        return score

    def _attention_role(self, value: Any) -> AttentionRole:
        try:
            return AttentionRole(str(value))
        except ValueError as exc:
            raise ValueError("recommended_attention_role is invalid") from exc
