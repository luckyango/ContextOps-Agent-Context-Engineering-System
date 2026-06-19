"""Executes compression plans for context bundle items."""

from __future__ import annotations

import re

from contextops.core.models import ContextAction, ContextBundle, ContextBundleItem


class ExtractiveCompressor:
    """Deterministic compressor that keeps leading relevant sentences.

    This is intentionally simple and local. It makes the compression pipeline
    real without requiring an LLM call, and it gives tests stable output.
    """

    def compress(self, text: str, target_chars: int) -> str:
        if target_chars <= 0:
            raise ValueError("target_chars must be positive")
        if len(text) <= target_chars:
            return text

        sentences = self._split_sentences(text)
        selected: list[str] = []
        used_chars = 0

        for sentence in sentences:
            next_len = len(sentence) if not selected else len(sentence) + 1
            if selected and used_chars + next_len > target_chars:
                break
            if not selected and len(sentence) > target_chars:
                return sentence[: max(0, target_chars - 3)].rstrip() + "..."
            selected.append(sentence)
            used_chars += next_len

        if not selected:
            return text[: max(0, target_chars - 3)].rstrip() + "..."

        summary = " ".join(selected).strip()
        if len(summary) < len(text):
            return summary.rstrip(".") + "."
        return summary

    def _split_sentences(self, text: str) -> list[str]:
        sentences = re.split(r"(?<=[.!?])\s+", text.strip())
        return [sentence.strip() for sentence in sentences if sentence.strip()]


class CompressionEngine:
    """Applies compression to items marked with ContextAction.SUMMARIZE."""

    def __init__(self, compressor: ExtractiveCompressor | None = None) -> None:
        self.compressor = compressor or ExtractiveCompressor()

    def apply(self, bundle: ContextBundle) -> ContextBundle:
        compressed_items = tuple(self._apply_to_item(item) for item in bundle.items)
        return ContextBundle(task=bundle.task, items=compressed_items)

    def _apply_to_item(self, item: ContextBundleItem) -> ContextBundleItem:
        if item.action != ContextAction.SUMMARIZE:
            return item

        target_chars = item.final_chars or len(item.source.content)
        compressed = self.compressor.compress(item.source.content, target_chars)

        return ContextBundleItem(
            candidate=item.candidate,
            attention_role=item.attention_role,
            reason=item.reason,
            action=item.action,
            original_chars=item.original_chars,
            final_chars=len(compressed),
            budget_reason=item.budget_reason,
            rendered_content=compressed,
            compression_reason="Compressed with deterministic extractive compressor.",
        )
