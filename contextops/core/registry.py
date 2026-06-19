"""In-memory context source registry.

The registry is intentionally small in the first milestone. It provides a clear
contract for later SQLite and vector-store backed implementations.
"""

from __future__ import annotations

from collections.abc import Iterable

from contextops.core.models import ContextQuery, ContextScope, ContextSource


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

    def __init__(self, sources: Iterable[ContextSource] | None = None) -> None:
        self._sources: dict[str, ContextSource] = {}
        for source in sources or ():
            self.add(source)

    def add(self, source: ContextSource) -> None:
        if source.id in self._sources:
            raise ValueError(f"Context source already exists: {source.id}")
        self._sources[source.id] = source

    def get(self, source_id: str) -> ContextSource:
        try:
            return self._sources[source_id]
        except KeyError as exc:
            raise KeyError(f"Unknown context source: {source_id}") from exc

    def list_sources(self) -> list[ContextSource]:
        return list(self._sources.values())

    def search(self, query: ContextQuery) -> list[ContextSource]:
        sources = self.list_sources()

        if query.scope is not None:
            visible_scopes = VISIBLE_SCOPES[query.scope]
            sources = [source for source in sources if source.scope in visible_scopes]

        if query.types:
            allowed_types = set(query.types)
            sources = [source for source in sources if source.type in allowed_types]

        if query.categories:
            allowed_categories = set(query.categories)
            sources = [
                source for source in sources if source.category in allowed_categories
            ]

        sources = [
            source for source in sources if source.importance >= query.min_importance
        ]

        return sorted(
            sources,
            key=lambda source: (source.importance, source.recency, source.created_at),
            reverse=True,
        )
