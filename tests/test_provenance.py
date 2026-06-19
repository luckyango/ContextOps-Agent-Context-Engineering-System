import unittest

from contextops.core.models import (
    AttentionRole,
    ContextAction,
    ContextBundle,
    ContextBundleItem,
    ContextScope,
    ContextCandidate,
    ContextType,
)
from contextops.core.provenance import ProvenanceTracker


class ProvenanceTrackerTests(unittest.TestCase):
    def test_trace_records_source_layout_budget_and_compression(self) -> None:
        source = ContextCandidate.create(
            id="doc_payment_retry",
            type=ContextType.DOC,
            content="Payment retries use exponential backoff.",
            scope=ContextScope.PROJECT,
            category="payment_retry",
            source_uri="docs/payment_retry.md",
        )
        item = ContextBundleItem(
            candidate=source,
            attention_role=AttentionRole.MIDDLE_SUPPORT,
            reason="Placed in middle as supporting evidence.",
            action=ContextAction.SUMMARIZE,
            original_chars=39,
            final_chars=24,
            budget_reason="Marked for summarization by budget pressure.",
            rendered_content="Payment retries use backoff.",
            compression_reason="Compressed with deterministic extractive compressor.",
        )
        bundle = ContextBundle(task="Fix payment retry logic.", items=(item,))

        record = ProvenanceTracker().trace(bundle)[0]

        self.assertEqual("doc_payment_retry", record.source_id)
        self.assertEqual("docs/payment_retry.md", record.source_uri)
        self.assertEqual("middle_support", record.attention_role)
        self.assertEqual("summarize", record.action)
        self.assertEqual(39, record.original_chars)
        self.assertEqual(24, record.final_chars)
        self.assertTrue(record.rendered)
        self.assertIn("budget pressure", record.budget_reason)
        self.assertIsNotNone(record.compression_reason)

    def test_trace_marks_dropped_items_as_not_rendered(self) -> None:
        source = ContextCandidate.create(
            id="old_note",
            type=ContextType.MEMORY,
            content="Old note.",
        )
        item = ContextBundleItem(
            candidate=source,
            attention_role=AttentionRole.MIDDLE_SUPPORT,
            reason="Low-priority memory.",
            action=ContextAction.DROP,
            original_chars=9,
            final_chars=0,
            budget_reason="Dropped because higher-priority context consumed the budget.",
        )
        bundle = ContextBundle(task="Fix the issue.", items=(item,))

        record = ProvenanceTracker().trace(bundle)[0]

        self.assertFalse(record.rendered)


if __name__ == "__main__":
    unittest.main()
