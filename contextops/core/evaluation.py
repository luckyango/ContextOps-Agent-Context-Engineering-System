"""Deterministic evaluation for context engineering strategies."""

from __future__ import annotations

from dataclasses import dataclass

from contextops.core.models import ContextBundle
from contextops.core.provenance import ProvenanceRecord, ProvenanceTracker


@dataclass(frozen=True)
class EvaluationScenario:
    """Expected properties for a context bundle."""

    name: str
    task: str
    required_source_ids: tuple[str, ...] = ()
    front_anchor_source_ids: tuple[str, ...] = ()
    max_total_chars: int | None = None
    require_provenance: bool = True


@dataclass(frozen=True)
class EvaluationResult:
    """Pass/fail result for one evaluated bundle."""

    scenario: str
    strategy: str
    passed: bool
    checks: dict[str, bool]
    total_chars: int
    notes: tuple[str, ...]


class ContextEvaluator:
    """Evaluates whether a bundle satisfies deterministic context requirements."""

    def __init__(self, provenance_tracker: ProvenanceTracker | None = None) -> None:
        self.provenance_tracker = provenance_tracker or ProvenanceTracker()

    def evaluate(
        self,
        scenario: EvaluationScenario,
        strategy: str,
        bundle: ContextBundle,
    ) -> EvaluationResult:
        records = self.provenance_tracker.trace(bundle)
        rendered_records = tuple(record for record in records if record.rendered)
        total_chars = sum(record.final_chars for record in rendered_records)

        checks = {
            "required_sources_present": self._has_required_sources(
                records,
                scenario.required_source_ids,
            ),
            "front_anchor_sources_placed": self._has_front_anchor_sources(
                records,
                scenario.front_anchor_source_ids,
            ),
            "within_budget": self._within_budget(total_chars, scenario.max_total_chars),
            "provenance_available": self._has_provenance(records, scenario.require_provenance),
        }
        notes = self._build_notes(scenario, records, total_chars)

        return EvaluationResult(
            scenario=scenario.name,
            strategy=strategy,
            passed=all(checks.values()),
            checks=checks,
            total_chars=total_chars,
            notes=notes,
        )

    def _has_required_sources(
        self,
        records: tuple[ProvenanceRecord, ...],
        required_source_ids: tuple[str, ...],
    ) -> bool:
        rendered_ids = {record.source_id for record in records if record.rendered}
        return all(source_id in rendered_ids for source_id in required_source_ids)

    def _has_front_anchor_sources(
        self,
        records: tuple[ProvenanceRecord, ...],
        front_anchor_source_ids: tuple[str, ...],
    ) -> bool:
        front_anchor_ids = {
            record.source_id
            for record in records
            if record.rendered and record.attention_role == "front_anchor"
        }
        return all(source_id in front_anchor_ids for source_id in front_anchor_source_ids)

    def _within_budget(self, total_chars: int, max_total_chars: int | None) -> bool:
        if max_total_chars is None:
            return True
        return total_chars <= max_total_chars

    def _has_provenance(
        self,
        records: tuple[ProvenanceRecord, ...],
        require_provenance: bool,
    ) -> bool:
        if not require_provenance:
            return True
        return bool(records) and all(record.source_id for record in records)

    def _build_notes(
        self,
        scenario: EvaluationScenario,
        records: tuple[ProvenanceRecord, ...],
        total_chars: int,
    ) -> tuple[str, ...]:
        rendered_ids = {record.source_id for record in records if record.rendered}
        missing = [
            source_id
            for source_id in scenario.required_source_ids
            if source_id not in rendered_ids
        ]
        notes: list[str] = []
        if missing:
            notes.append(f"Missing required sources: {', '.join(missing)}")
        if scenario.max_total_chars is not None and total_chars > scenario.max_total_chars:
            notes.append(
                f"Budget exceeded: {total_chars} > {scenario.max_total_chars} chars"
            )
        return tuple(notes)
