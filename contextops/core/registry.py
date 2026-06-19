"""In-memory context source registry.

The registry is intentionally small in the first milestone. It provides a clear
contract for later SQLite and vector-store backed implementations.
"""

from __future__ import annotations

from collections.abc import Iterable

from contextops.core.models import ContextCandidate, ContextQuery, ContextScope


VISIBLE_SCOPES: dict[ContextScope, set[ContextScope]] = {
    ContextScope.GLOBAL: {ContextScope.GLOBAL},
    ContextScope.PROJECT: {ContextScope.GLOBAL, ContextScope.PROJECT},
    ContextScope.SESSION: {
        ContextScope.GLOBAL,
        ContextScope.PROJECT,
        ContextScope.SESSION,
    },
    ContextScope.TASK: {
        ContextScope.GLOBAL,
        ContextScope.PROJECT,
        ContextScope.SESSION,
        ContextScope.TASK,
    },
}


class ContextRegistry:
    """Stores and filters context sources by metadata."""

    def __init__(self, candidates: Iterable[ContextCandidate] | None = None) -> None:
        self._candidates: dict[str, ContextCandidate] = {}
        for candidate in candidates or ():
            self.add(candidate)

    def add(self, candidate: ContextCandidate) -> None:
        if candidate.source.id in self._candidates:
            raise ValueError(f"Context source already exists: {candidate.source.id}")
        self._candidates[candidate.source.id] = candidate

    def get(self, source_id: str) -> ContextCandidate:
        try:
            return self._candidates[source_id]
        except KeyError as exc:
            raise KeyError(f"Unknown context source: {source_id}") from exc

    def list_candidates(self) -> list[ContextCandidate]:
        return list(self._candidates.values())

    def search(self, query: ContextQuery) -> list[ContextCandidate]:
        candidates = self.list_candidates()

        if query.scope is not None:
            visible_scopes = VISIBLE_SCOPES[query.scope]
            candidates = [
                candidate
                for candidate in candidates
                if candidate.metadata.scope in visible_scopes
            ]

        if query.types:
            allowed_types = set(query.types)
            candidates = [
                candidate
                for candidate in candidates
                if candidate.metadata.type in allowed_types
            ]

        if query.categories:
            allowed_categories = set(query.categories)
            candidates = [
                candidate
                for candidate in candidates
                if candidate.metadata.category in allowed_categories
            ]

        candidates = [
            candidate
            for candidate in candidates
            if candidate.metadata.base_importance >= query.min_importance
        ]

        return sorted(
            candidates,
            key=lambda candidate: (
                candidate.metadata.base_importance,
                candidate.metadata.recency,
                candidate.source.created_at,
            ),
            reverse=True,
        )
