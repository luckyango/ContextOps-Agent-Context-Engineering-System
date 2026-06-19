"""Provenance tracing for rendered context bundles."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from typing import Any

from contextops.core.models import ContextBundle


@dataclass(frozen=True)
class ProvenanceRecord:
    """Audit trail for one context item in a bundle."""

    task: str
    source_id: str
    source_uri: str | None
    source_type: str
    scope: str
    category: str
    attention_role: str
    action: str
    original_chars: int
    final_chars: int
    placement_reason: str
    budget_reason: str
    compression_reason: str | None
    rendered: bool
    traced_at: datetime

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["traced_at"] = self.traced_at.isoformat()
        return data


class ProvenanceTracker:
    """Builds structured audit records from a final context bundle."""

    def trace(self, bundle: ContextBundle) -> tuple[ProvenanceRecord, ...]:
        traced_at = datetime.now(timezone.utc)
        return tuple(
            ProvenanceRecord(
                task=bundle.task,
                source_id=item.source.id,
                source_uri=item.source.source_uri,
                source_type=item.candidate.metadata.type.value,
                scope=item.candidate.metadata.scope.value,
                category=item.candidate.metadata.category,
                attention_role=item.attention_role.value,
                action=item.action.value,
                original_chars=item.original_chars,
                final_chars=item.final_chars,
                placement_reason=item.reason,
                budget_reason=item.budget_reason,
                compression_reason=item.compression_reason,
                rendered=item.action.value != "drop",
                traced_at=traced_at,
            )
            for item in bundle.items
        )
