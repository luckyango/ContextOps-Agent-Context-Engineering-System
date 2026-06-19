import unittest

from contextops.core.compression import CompressionPolicy, CompressionTrigger
from contextops.core.models import (
    AttentionRole,
    ContextBundleItem,
    ContextCandidate,
    ContextType,
)


class CompressionPolicyTests(unittest.TestCase):
    def test_keeps_high_importance_front_anchor_uncompressed(self) -> None:
        source = ContextCandidate.create(
            id="api_rule",
            type=ContextType.RULE,
            content="Do not change public APIs.",
            base_importance=0.95,
        )
        item = ContextBundleItem(
            candidate=source,
            attention_role=AttentionRole.FRONT_ANCHOR,
            reason="Hard constraint.",
        )

        decision = CompressionPolicy(middle_zone_char_threshold=10).decide(item)

        self.assertFalse(decision.should_compress)
        self.assertEqual(CompressionTrigger.NONE, decision.trigger)

    def test_compresses_long_middle_support(self) -> None:
        source = ContextCandidate.create(
            id="long_doc",
            type=ContextType.DOC,
            content="Long background. " * 20,
        )
        item = ContextBundleItem(
            candidate=source,
            attention_role=AttentionRole.MIDDLE_SUPPORT,
            reason="Supporting evidence.",
        )

        decision = CompressionPolicy(middle_zone_char_threshold=80).decide(item)

        self.assertTrue(decision.should_compress)
        self.assertEqual(CompressionTrigger.MIDDLE_ZONE, decision.trigger)

    def test_compresses_historical_sources(self) -> None:
        source = ContextCandidate.create(
            id="old_tool_result",
            type=ContextType.TOOL_RESULT,
            content="Old failing test output.",
            attributes={"lifecycle_stage": "historical"},
        )
        item = ContextBundleItem(
            candidate=source,
            attention_role=AttentionRole.MIDDLE_SUPPORT,
            reason="Old observation.",
        )

        decision = CompressionPolicy().decide(item)

        self.assertTrue(decision.should_compress)
        self.assertEqual(CompressionTrigger.LIFECYCLE, decision.trigger)

    def test_compresses_duplicate_sources(self) -> None:
        source = ContextCandidate.create(
            id="overlap_doc",
            type=ContextType.DOC,
            content="Payment retry policy duplicate.",
            attributes={"duplicate_score": 0.9},
        )
        item = ContextBundleItem(
            candidate=source,
            attention_role=AttentionRole.MIDDLE_SUPPORT,
            reason="Supporting evidence.",
        )

        decision = CompressionPolicy().decide(item)

        self.assertTrue(decision.should_compress)
        self.assertEqual(CompressionTrigger.DUPLICATE, decision.trigger)


if __name__ == "__main__":
    unittest.main()
