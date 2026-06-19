"""Budget decisions for context bundle items.

The first implementation uses character counts instead of model tokenizer
counts. That keeps demos deterministic and gives the later tokenizer-backed
implementation a narrow interface to replace.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from contextops.core.compression import CompressionPolicy, CompressionTrigger
from contextops.core.models import AttentionRole, ContextAction, ContextBundleItem


@dataclass(frozen=True)
class ContextBudget:
    """Character budget for the full context window and each layout region."""

    total_chars: int
    role_budgets: dict[AttentionRole, int] = field(default_factory=dict)
    summarize_threshold: float = 0.85

    def __post_init__(self) -> None:
        if self.total_chars <= 0:
            raise ValueError("total_chars must be positive")
        if not 0.0 < self.summarize_threshold <= 1.0:
            raise ValueError("summarize_threshold must be between 0.0 and 1.0")
        for role, budget in self.role_budgets.items():
            if budget <= 0:
                raise ValueError(f"role budget for {role.value} must be positive")

    def budget_for_role(self, role: AttentionRole) -> int:
        return self.role_budgets.get(role, self.total_chars)


class BudgetManager:
    """Applies keep, summarize, or drop decisions to selected bundle items."""

    def __init__(
        self,
        budget: ContextBudget,
        compression_policy: CompressionPolicy | None = None,
    ) -> None:
        self.budget = budget
        self.compression_policy = compression_policy or CompressionPolicy()

    def apply(self, items: tuple[ContextBundleItem, ...]) -> tuple[ContextBundleItem, ...]:
        role_usage = {role: 0 for role in AttentionRole}
        total_usage = 0
        budgeted_items: list[ContextBundleItem] = []

        for item in items:
            original_chars = len(item.source.content)
            role = item.attention_role
            role_budget = self.budget.budget_for_role(role)
            projected_role_usage = role_usage[role] + original_chars
            projected_total_usage = total_usage + original_chars
            compression_decision = self.compression_policy.decide(item)

            if self._must_keep(item):
                action = ContextAction.KEEP
                final_chars = original_chars
                reason = "Kept because this item is a high-priority anchor."
            elif compression_decision.should_compress:
                action = ContextAction.SUMMARIZE
                final_chars = self._estimated_summary_chars(original_chars)
                reason = (
                    f"Marked for summarization by compression policy "
                    f"({compression_decision.trigger.value}): "
                    f"{compression_decision.reason}"
                )
            elif self._should_summarize(item, projected_role_usage, role_budget):
                action = ContextAction.SUMMARIZE
                final_chars = self._estimated_summary_chars(original_chars)
                reason = (
                    f"Marked for summarization by compression policy "
                    f"({CompressionTrigger.BUDGET_PRESSURE.value}): "
                    "Projected usage exceeds the budget threshold."
                )
            elif (
                projected_role_usage <= role_budget
                and projected_total_usage <= self.budget.total_chars
            ):
                action = ContextAction.KEEP
                final_chars = original_chars
                reason = "Kept within role and total budget."
            else:
                action = ContextAction.DROP
                final_chars = 0
                reason = "Dropped because higher-priority context already consumed the budget."

            role_usage[role] += final_chars
            total_usage += final_chars
            budgeted_items.append(
                ContextBundleItem(
                    candidate=item.candidate,
                    attention_role=item.attention_role,
                    reason=item.reason,
                    action=action,
                    original_chars=original_chars,
                    final_chars=final_chars,
                    budget_reason=reason,
                    rendered_content=item.rendered_content,
                    compression_reason=item.compression_reason,
                )
            )

        return tuple(budgeted_items)

    def _must_keep(self, item: ContextBundleItem) -> bool:
        return (
            item.attention_role == AttentionRole.FRONT_ANCHOR
            and item.candidate.metadata.base_importance >= 0.9
        )

    def _should_summarize(
        self,
        item: ContextBundleItem,
        projected_role_usage: int,
        role_budget: int,
    ) -> bool:
        if item.attention_role == AttentionRole.FRONT_ANCHOR:
            return False
        return projected_role_usage > role_budget * self.budget.summarize_threshold

    def _estimated_summary_chars(self, original_chars: int) -> int:
        return min(original_chars, max(80, int(original_chars * 0.4)))
