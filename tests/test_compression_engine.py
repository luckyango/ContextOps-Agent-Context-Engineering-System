import unittest

from contextops.core.compression_engine import CompressionEngine, ExtractiveCompressor
from contextops.core.models import (
    AttentionRole,
    ContextAction,
    ContextBundle,
    ContextBundleItem,
    ContextCandidate,
    ContextType,
)


class CompressionEngineTests(unittest.TestCase):
    def test_extractive_compressor_shortens_long_text(self) -> None:
        compressor = ExtractiveCompressor()
        text = "First useful sentence. Second useful sentence. Third detail."

        compressed = compressor.compress(text, target_chars=28)

        self.assertEqual("First useful sentence.", compressed)

    def test_engine_compresses_summarize_items(self) -> None:
        source = ContextCandidate.create(
            id="doc",
            type=ContextType.DOC,
            content="First useful sentence. Second detail that should be omitted.",
        )
        item = ContextBundleItem(
            candidate=source,
            attention_role=AttentionRole.MIDDLE_SUPPORT,
            reason="Supporting evidence.",
            action=ContextAction.SUMMARIZE,
            original_chars=len(source.content),
            final_chars=25,
        )
        bundle = ContextBundle(task="Fix the issue.", items=(item,))

        compressed_bundle = CompressionEngine().apply(bundle)
        compressed_item = compressed_bundle.items[0]

        self.assertEqual("First useful sentence.", compressed_item.rendered_content)
        self.assertLess(compressed_item.final_chars, compressed_item.original_chars)
        self.assertIsNotNone(compressed_item.compression_reason)

    def test_engine_keeps_non_summarize_items_unchanged(self) -> None:
        source = ContextCandidate.create(
            id="rule",
            type=ContextType.RULE,
            content="Critical rule.",
        )
        item = ContextBundleItem(
            candidate=source,
            attention_role=AttentionRole.FRONT_ANCHOR,
            reason="Hard constraint.",
            action=ContextAction.KEEP,
        )
        bundle = ContextBundle(task="Fix the issue.", items=(item,))

        compressed_bundle = CompressionEngine().apply(bundle)

        self.assertIs(item, compressed_bundle.items[0])


if __name__ == "__main__":
    unittest.main()
