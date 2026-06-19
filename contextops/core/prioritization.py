"""Context prioritization after retrieval or registry filtering."""

from __future__ import annotations

import re
from dataclasses import dataclass

from contextops.core.context_judging import LLMContextJudge
from contextops.core.models import AttentionRole, ContextCandidate, ContextQuery, ContextScope


@dataclass(frozen=True)
class PrioritizationWeights:
    """Weights for context selection signals."""

    relevance: float = 0.35
    importance: float = 0.25
    recency: float = 0.15
    scope: float = 0.15
    attention: float = 0.10
    duplicate_penalty: float = 0.20


@dataclass(frozen=True)
class PrioritizedContext:
    """A context source with selection score and explanation."""

    candidate: ContextCandidate
    final_score: float
    relevance_score: float
    scope_score: float
    attention_score: float
    duplicate_penalty: float
    reason: str

    @property
    def source_id(self) -> str:
        return self.candidate.source.id


class ContextPrioritizer:
    """Ranks context candidates for agent context assembly."""

    def __init__(self, weights: PrioritizationWeights | None = None) -> None:
        self.weights = weights or PrioritizationWeights()

    def rank(
        self,
        query: ContextQuery,
        candidates: list[ContextCandidate],
    ) -> tuple[PrioritizedContext, ...]:
        ranked = tuple(self._score(query, candidate) for candidate in candidates)
        return tuple(
            sorted(
                ranked,
                key=lambda item: (
                    item.final_score,
                    item.candidate.metadata.base_importance,
                    item.candidate.metadata.recency,
                    item.candidate.source.created_at,
                ),
                reverse=True,
            )
        )

    def _score(self, query: ContextQuery, candidate: ContextCandidate) -> PrioritizedContext:
        relevance_score = self._lexical_relevance(query.task, candidate)
        scope_score = self._scope_score(query.scope, candidate.metadata.scope)
        attention_score = self._attention_score(candidate.metadata.suggested_attention_role)
        duplicate_penalty = float(candidate.metadata.attributes.get("duplicate_score", 0.0))

        final_score = (
            self.weights.relevance * relevance_score
            + self.weights.importance * candidate.metadata.base_importance
            + self.weights.recency * candidate.metadata.recency
            + self.weights.scope * scope_score
            + self.weights.attention * attention_score
            - self.weights.duplicate_penalty * duplicate_penalty
        )
        final_score = max(0.0, min(1.0, final_score))

        return PrioritizedContext(
            candidate=candidate,
            final_score=final_score,
            relevance_score=relevance_score,
            scope_score=scope_score,
            attention_score=attention_score,
            duplicate_penalty=duplicate_penalty,
            reason=self._reason(
                candidate,
                relevance_score,
                scope_score,
                attention_score,
                duplicate_penalty,
            ),
        )

    def _lexical_relevance(self, task: str, candidate: ContextCandidate) -> float:
        task_terms = self._terms(task)
        context_terms = self._terms(
            f"{candidate.metadata.category} {candidate.source.content}"
        )
        if not task_terms or not context_terms:
            return 0.0
        overlap = task_terms & context_terms
        return len(overlap) / len(task_terms)

    def _terms(self, text: str) -> set[str]:
        return {
            term
            for term in re.findall(r"[a-zA-Z0-9_]+", text.lower())
            if len(term) > 2
        }

    def _scope_score(
        self,
        query_scope: ContextScope | None,
        source_scope: ContextScope,
    ) -> float:
        if query_scope is None:
            return 0.5
        if query_scope == source_scope:
            return 1.0
        if source_scope == ContextScope.GLOBAL:
            return 0.9
        if query_scope == ContextScope.TASK and source_scope == ContextScope.PROJECT:
            return 0.8
        if query_scope == ContextScope.TASK and source_scope == ContextScope.SESSION:
            return 0.7
        return 0.4

    def _attention_score(self, role: AttentionRole | None) -> float:
        if role == AttentionRole.FRONT_ANCHOR:
            return 1.0
        if role == AttentionRole.BACK_ANCHOR:
            return 0.9
        if role == AttentionRole.MIDDLE_SUPPORT:
            return 0.5
        return 0.4

    def _reason(
        self,
        candidate: ContextCandidate,
        relevance_score: float,
        scope_score: float,
        attention_score: float,
        duplicate_penalty: float,
    ) -> str:
        signals: list[str] = []
        if relevance_score >= 0.5:
            signals.append("high lexical relevance")
        elif relevance_score > 0.0:
            signals.append("partial lexical relevance")
        if candidate.metadata.base_importance >= 0.85:
            signals.append("high importance")
        if scope_score >= 0.8:
            signals.append("strong scope match")
        if attention_score >= 0.9:
            signals.append("anchor placement boost")
        if duplicate_penalty >= 0.75:
            signals.append("duplicate penalty")
        if not signals:
            signals.append("low-priority supporting context")
        return "; ".join(signals)


class LLMEnhancedContextPrioritizer(ContextPrioritizer):
    """Ranks candidates with LLM judgments plus deterministic fallback signals."""

    def __init__(
        self,
        judge: LLMContextJudge,
        weights: PrioritizationWeights | None = None,
    ) -> None:
        super().__init__(weights)
        self.judge = judge

    def _score(self, query: ContextQuery, candidate: ContextCandidate) -> PrioritizedContext:
        baseline = super()._score(query, candidate)
        judgment = self.judge.judge(query, candidate)

        if not judgment.should_include:
            final_score = min(baseline.final_score, 0.2)
        else:
            final_score = (
                0.45 * judgment.relevance
                + 0.35 * judgment.task_importance
                + 0.10 * baseline.scope_score
                + 0.10 * self._attention_score(judgment.recommended_attention_role)
                - self.weights.duplicate_penalty * baseline.duplicate_penalty
            )
        final_score = max(0.0, min(1.0, final_score))

        reason = (
            f"LLM judge: {judgment.reason}; "
            f"baseline signals: {baseline.reason}"
        )
        return PrioritizedContext(
            candidate=candidate,
            final_score=final_score,
            relevance_score=judgment.relevance,
            scope_score=baseline.scope_score,
            attention_score=self._attention_score(judgment.recommended_attention_role),
            duplicate_penalty=baseline.duplicate_penalty,
            reason=reason,
        )
