import unittest

from contextops.core.models import (
    AttentionRole,
    ContextQuery,
    ContextScope,
    ContextCandidate,
    ContextType,
)
from contextops.core.prioritization import ContextPrioritizer


class ContextPrioritizerTests(unittest.TestCase):
    def test_boosts_high_importance_anchor_even_with_partial_relevance(self) -> None:
        api_rule = ContextCandidate.create(
            id="rule_api_compat",
            type=ContextType.RULE,
            content="Do not change the public API without a migration note.",
            scope=ContextScope.PROJECT,
            category="api_contract",
            base_importance=0.95,
            recency=0.4,
            attention_role=AttentionRole.FRONT_ANCHOR,
        )
        retry_doc = ContextCandidate.create(
            id="doc_retry",
            type=ContextType.DOC,
            content="Payment retry logic uses exponential backoff.",
            scope=ContextScope.PROJECT,
            category="payment_retry",
            base_importance=0.6,
            recency=0.6,
            attention_role=AttentionRole.MIDDLE_SUPPORT,
        )
        query = ContextQuery(
            task="Fix payment retry logic without changing public API.",
            scope=ContextScope.TASK,
        )

        ranked = ContextPrioritizer().rank(query, [retry_doc, api_rule])

        self.assertEqual("rule_api_compat", ranked[0].candidate.source.id)
        self.assertIn("high importance", ranked[0].reason)
        self.assertIn("anchor placement boost", ranked[0].reason)

    def test_applies_duplicate_penalty(self) -> None:
        unique_doc = ContextCandidate.create(
            id="unique_doc",
            type=ContextType.DOC,
            content="Payment retry logic uses exponential backoff.",
            category="payment_retry",
            base_importance=0.8,
        )
        duplicate_doc = ContextCandidate.create(
            id="duplicate_doc",
            type=ContextType.DOC,
            content="Payment retry logic uses exponential backoff.",
            category="payment_retry",
            base_importance=0.8,
            attributes={"duplicate_score": 0.9},
        )
        query = ContextQuery(task="Fix payment retry logic.", scope=ContextScope.TASK)

        ranked = ContextPrioritizer().rank(query, [duplicate_doc, unique_doc])

        self.assertEqual("unique_doc", ranked[0].candidate.source.id)
        self.assertGreater(ranked[0].final_score, ranked[1].final_score)
        self.assertIn("duplicate penalty", ranked[1].reason)


if __name__ == "__main__":
    unittest.main()
