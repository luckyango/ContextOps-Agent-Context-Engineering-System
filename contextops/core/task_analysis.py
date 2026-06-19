"""LLM-backed task understanding for context engineering."""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any

from contextops.core.models import ContextQuery, ContextScope, ContextType
from contextops.llm.base import LLMClient


@dataclass(frozen=True)
class TaskAnalysis:
    """Structured interpretation of a user task."""

    task_type: str
    domain: str
    hard_constraints: tuple[str, ...]
    success_criteria: tuple[str, ...]
    needed_context_types: tuple[str, ...]
    risk_keywords: tuple[str, ...]
    retrieval_queries: tuple[str, ...]


class LLMTaskAnalyzer:
    """Uses an LLM to infer what context the task needs."""

    def __init__(self, client: LLMClient) -> None:
        self.client = client

    def analyze(self, task: str) -> TaskAnalysis:
        if not task.strip():
            raise ValueError("task cannot be empty")

        response = self.client.complete(self._prompt(task))
        payload = self._parse_json(response)
        return TaskAnalysis(
            task_type=str(payload.get("task_type", "unknown")),
            domain=str(payload.get("domain", "general")),
            hard_constraints=self._as_tuple(payload.get("hard_constraints")),
            success_criteria=self._as_tuple(payload.get("success_criteria")),
            needed_context_types=self._as_tuple(payload.get("needed_context_types")),
            risk_keywords=self._as_tuple(payload.get("risk_keywords")),
            retrieval_queries=self._as_tuple(payload.get("retrieval_queries")),
        )

    def build_query(
        self,
        task: str,
        scope: ContextScope = ContextScope.TASK,
        min_importance: float = 0.0,
    ) -> ContextQuery:
        analysis = self.analyze(task)
        context_types = tuple(
            context_type
            for context_type in ContextType
            if context_type.value in set(analysis.needed_context_types)
        )
        return ContextQuery(
            task=task,
            scope=scope,
            types=context_types,
            categories=(),
            min_importance=min_importance,
        )

    def _prompt(self, task: str) -> str:
        return (
            "You are a context engineering task analyzer.\n"
            "Extract the task type, domain, hard constraints, success criteria, "
            "needed context source types, risk keywords, and retrieval queries.\n"
            "Return strict JSON with keys: task_type, domain, hard_constraints, "
            "success_criteria, needed_context_types, risk_keywords, retrieval_queries.\n\n"
            f"Task: {task}"
        )

    def _parse_json(self, response: str) -> dict[str, Any]:
        try:
            parsed = json.loads(response)
        except json.JSONDecodeError as exc:
            raise ValueError("LLM task analysis response was not valid JSON") from exc
        if not isinstance(parsed, dict):
            raise ValueError("LLM task analysis response must be a JSON object")
        return parsed

    def _as_tuple(self, value: Any) -> tuple[str, ...]:
        if value is None:
            return ()
        if not isinstance(value, list):
            raise ValueError("Expected list value in task analysis response")
        return tuple(str(item) for item in value)
