"""Context bundle construction."""

from __future__ import annotations

from contextops.core.models import (
    ATTENTION_ROLE_ORDER,
    AttentionRole,
    ContextBundle,
    ContextBundleItem,
    ContextAction,
    ContextCandidate,
    ContextQuery,
    ContextType,
)
from contextops.core.registry import ContextRegistry
from contextops.core.budgeting import BudgetManager
from contextops.core.prioritization import ContextPrioritizer


DEFAULT_ATTENTION_ROLES: dict[ContextType, AttentionRole] = {
    ContextType.RULE: AttentionRole.FRONT_ANCHOR,
    ContextType.DOC: AttentionRole.MIDDLE_SUPPORT,
    ContextType.MEMORY: AttentionRole.MIDDLE_SUPPORT,
    ContextType.CONVERSATION: AttentionRole.MIDDLE_SUPPORT,
    ContextType.TASK_STATE: AttentionRole.BACK_ANCHOR,
    ContextType.TOOL_RESULT: AttentionRole.BACK_ANCHOR,
}


ROLE_LABELS: dict[AttentionRole, str] = {
    AttentionRole.FRONT_ANCHOR: "Front Anchor",
    AttentionRole.MIDDLE_SUPPORT: "Middle Support",
    AttentionRole.BACK_ANCHOR: "Back Anchor",
}


class ContextBuilder:
    """Builds attention-aware context bundles from registered sources."""

    def __init__(
        self,
        registry: ContextRegistry,
        budget_manager: BudgetManager | None = None,
        prioritizer: ContextPrioritizer | None = None,
    ) -> None:
        self.registry = registry
        self.budget_manager = budget_manager
        self.prioritizer = prioritizer

    def build(self, query: ContextQuery) -> ContextBundle:
        candidates = self.registry.search(query)
        if self.prioritizer is not None:
            candidates = [
                item.candidate for item in self.prioritizer.rank(query, candidates)
            ]

        items = tuple(
            ContextBundleItem(
                candidate=candidate,
                attention_role=self._resolve_attention_role(candidate),
                reason=self._placement_reason(candidate),
            )
            for candidate in candidates
        )
        if self.budget_manager is not None:
            items = self.budget_manager.apply(items)
        return ContextBundle(task=query.task, items=items)

    def render(self, bundle: ContextBundle) -> str:
        sections = [f"# Task\n{bundle.task}"]

        for role in ATTENTION_ROLE_ORDER:
            role_items = bundle.items_for_role(role)
            if not role_items:
                continue

            lines = [f"# {ROLE_LABELS[role]}"]
            for item in role_items:
                if item.action == ContextAction.DROP:
                    continue
                source = item.source
                source_uri = f" ({source.source_uri})" if source.source_uri else ""
                action = f" action={item.action.value}"
                lines.append(f"- [{source.id}]{source_uri}{action} {item.content_for_render}")
            sections.append("\n".join(lines))

        return "\n\n".join(sections)

    def _resolve_attention_role(self, candidate: ContextCandidate) -> AttentionRole:
        if candidate.metadata.suggested_attention_role is not None:
            return candidate.metadata.suggested_attention_role
        return DEFAULT_ATTENTION_ROLES[candidate.metadata.type]

    def _placement_reason(self, candidate: ContextCandidate) -> str:
        role = self._resolve_attention_role(candidate)
        if role == AttentionRole.FRONT_ANCHOR:
            return "Placed near the front because it carries durable rules or hard constraints."
        if role == AttentionRole.BACK_ANCHOR:
            return "Placed near the end because it reflects the latest task state or tool feedback."
        return "Placed in the middle because it provides supporting evidence or background context."
