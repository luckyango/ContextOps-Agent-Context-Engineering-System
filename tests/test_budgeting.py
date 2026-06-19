import unittest

from contextops.core.budgeting import BudgetManager, ContextBudget
from contextops.core.models import (
    AttentionRole,
    ContextAction,
    ContextBundleItem,
    ContextCandidate,
    ContextType,
)


class BudgetManagerTests(unittest.TestCase):
    def test_marks_middle_context_for_summarization_when_role_budget_is_tight(self) -> None:
        source = ContextCandidate.create(
            id="long_doc",
            type=ContextType.DOC,
            content="Payment retry background. " * 20,
            base_importance=0.7,
        )
        item = ContextBundleItem(
            candidate=source,
            attention_role=AttentionRole.MIDDLE_SUPPORT,
            reason="Supporting evidence.",
        )
        manager = BudgetManager(
            ContextBudget(
                total_chars=1000,
                role_budgets={AttentionRole.MIDDLE_SUPPORT: 120},
            )
        )

        result = manager.apply((item,))[0]

        self.assertEqual(ContextAction.SUMMARIZE, result.action)
        self.assertLess(result.final_chars, result.original_chars)

    def test_keeps_high_importance_front_anchor_even_when_over_budget(self) -> None:
        source = ContextCandidate.create(
            id="hard_rule",
            type=ContextType.RULE,
            content="Do not change the public API. " * 10,
            base_importance=0.95,
        )
        item = ContextBundleItem(
            candidate=source,
            attention_role=AttentionRole.FRONT_ANCHOR,
            reason="Hard constraint.",
        )
        manager = BudgetManager(ContextBudget(total_chars=80))

        result = manager.apply((item,))[0]

        self.assertEqual(ContextAction.KEEP, result.action)
        self.assertEqual(result.original_chars, result.final_chars)

    def test_summary_estimate_never_exceeds_original_length(self) -> None:
        source = ContextCandidate.create(
            id="short_doc",
            type=ContextType.DOC,
            content="Short support note.",
        )
        item = ContextBundleItem(
            candidate=source,
            attention_role=AttentionRole.MIDDLE_SUPPORT,
            reason="Supporting evidence.",
        )
        manager = BudgetManager(
            ContextBudget(
                total_chars=100,
                role_budgets={AttentionRole.MIDDLE_SUPPORT: 10},
            )
        )

        result = manager.apply((item,))[0]

        self.assertEqual(ContextAction.SUMMARIZE, result.action)
        self.assertLessEqual(result.final_chars, result.original_chars)


if __name__ == "__main__":
    unittest.main()
