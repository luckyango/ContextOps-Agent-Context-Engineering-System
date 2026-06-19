"""Compression policy decisions.

This module decides when context should be compressed. It does not perform the
compression itself; a later CompressionEngine can execute the plan with a fake
client, extractive summarizer, or LLM-backed summarizer.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from contextops.core.models import AttentionRole, ContextBundleItem, ContextType


class CompressionTrigger(str, Enum):
    """Why an item should be compressed."""

    NONE = "none"
    MIDDLE_ZONE = "middle_zone"
    SOURCE_TYPE = "source_type"
    LIFECYCLE = "lifecycle"
    DUPLICATE = "duplicate"
    BUDGET_PRESSURE = "budget_pressure"


@dataclass(frozen=True)
class CompressionDecision:
    """Policy output consumed by the budget manager."""

    should_compress: bool
    trigger: CompressionTrigger
    reason: str


class CompressionPolicy:
    """Determines whether a context item should be compressed."""

    def __init__(
        self,
        middle_zone_char_threshold: int = 800,
        duplicate_threshold: float = 0.75,
    ) -> None:
        if middle_zone_char_threshold <= 0:
            raise ValueError("middle_zone_char_threshold must be positive")
        if not 0.0 <= duplicate_threshold <= 1.0:
            raise ValueError("duplicate_threshold must be between 0.0 and 1.0")
        self.middle_zone_char_threshold = middle_zone_char_threshold
        self.duplicate_threshold = duplicate_threshold

    def decide(self, item: ContextBundleItem) -> CompressionDecision:
        source = item.source
        content_chars = len(source.content)

        if self._is_hard_constraint(item):
            return CompressionDecision(
                should_compress=False,
                trigger=CompressionTrigger.NONE,
                reason="Kept as-is because high-importance front anchors carry hard constraints.",
            )

        metadata = item.candidate.metadata
        duplicate_score = float(metadata.attributes.get("duplicate_score", 0.0))
        if duplicate_score >= self.duplicate_threshold:
            return CompressionDecision(
                should_compress=True,
                trigger=CompressionTrigger.DUPLICATE,
                reason="Compress because this source overlaps heavily with other selected context.",
            )

        lifecycle_stage = metadata.attributes.get("lifecycle_stage")
        if lifecycle_stage in {"historical", "stale", "post_run"}:
            return CompressionDecision(
                should_compress=True,
                trigger=CompressionTrigger.LIFECYCLE,
                reason="Compress because this source has moved from active state into history.",
            )

        if metadata.type in {ContextType.CONVERSATION, ContextType.TOOL_RESULT}:
            if metadata.recency < 0.9:
                return CompressionDecision(
                    should_compress=True,
                    trigger=CompressionTrigger.SOURCE_TYPE,
                    reason="Compress older conversations and tool results into concise observations.",
                )

        if (
            item.attention_role == AttentionRole.MIDDLE_SUPPORT
            and content_chars > self.middle_zone_char_threshold
        ):
            return CompressionDecision(
                should_compress=True,
                trigger=CompressionTrigger.MIDDLE_ZONE,
                reason="Compress long middle-zone support to reduce Lost-in-the-Middle risk.",
            )

        return CompressionDecision(
            should_compress=False,
            trigger=CompressionTrigger.NONE,
            reason="No compression trigger matched.",
        )

    def _is_hard_constraint(self, item: ContextBundleItem) -> bool:
        return (
            item.attention_role == AttentionRole.FRONT_ANCHOR
            and item.candidate.metadata.base_importance >= 0.9
        )
