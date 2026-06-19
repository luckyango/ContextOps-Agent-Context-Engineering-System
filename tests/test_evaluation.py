import unittest

from contextops.core.evaluation import ContextEvaluator, EvaluationScenario
from contextops.core.models import (
    AttentionRole,
    ContextAction,
    ContextBundle,
    ContextBundleItem,
    ContextCandidate,
    ContextType,
)


class ContextEvaluatorTests(unittest.TestCase):
    def test_passes_when_required_sources_and_front_anchor_are_present(self) -> None:
        source = ContextCandidate.create(
            id="rule_api_compat",
            type=ContextType.RULE,
            content="Do not change the public API.",
        )
        bundle = ContextBundle(
            task="Fix retry logic.",
            items=(
                ContextBundleItem(
                    candidate=source,
                    attention_role=AttentionRole.FRONT_ANCHOR,
                    reason="Hard constraint.",
                    action=ContextAction.KEEP,
                    original_chars=29,
                    final_chars=29,
                ),
            ),
        )
        scenario = EvaluationScenario(
            name="api_safety",
            task="Fix retry logic.",
            required_source_ids=("rule_api_compat",),
            front_anchor_source_ids=("rule_api_compat",),
            max_total_chars=40,
        )

        result = ContextEvaluator().evaluate(scenario, "attention_aware", bundle)

        self.assertTrue(result.passed)
        self.assertTrue(result.checks["required_sources_present"])
        self.assertTrue(result.checks["front_anchor_sources_placed"])

    def test_fails_when_required_source_is_missing(self) -> None:
        scenario = EvaluationScenario(
            name="api_safety",
            task="Fix retry logic.",
            required_source_ids=("rule_api_compat",),
        )
        bundle = ContextBundle(task="Fix retry logic.", items=())

        result = ContextEvaluator().evaluate(scenario, "baseline", bundle)

        self.assertFalse(result.passed)
        self.assertFalse(result.checks["required_sources_present"])
        self.assertIn("Missing required sources", result.notes[0])

    def test_fails_when_budget_is_exceeded(self) -> None:
        source = ContextCandidate.create(
            id="long_doc",
            type=ContextType.DOC,
            content="Long background.",
        )
        bundle = ContextBundle(
            task="Fix retry logic.",
            items=(
                ContextBundleItem(
                    candidate=source,
                    attention_role=AttentionRole.MIDDLE_SUPPORT,
                    reason="Supporting evidence.",
                    action=ContextAction.KEEP,
                    original_chars=200,
                    final_chars=200,
                ),
            ),
        )
        scenario = EvaluationScenario(
            name="budget_check",
            task="Fix retry logic.",
            max_total_chars=100,
        )

        result = ContextEvaluator().evaluate(scenario, "naive", bundle)

        self.assertFalse(result.passed)
        self.assertFalse(result.checks["within_budget"])


if __name__ == "__main__":
    unittest.main()
