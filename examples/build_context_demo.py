"""Small demo for the first ContextOps milestone."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from contextops.core.models import (
    ATTENTION_ROLE_ORDER,
    AttentionRole,
    ContextScope,
    ContextCandidate,
    ContextType,
)
from contextops.core.budgeting import BudgetManager, ContextBudget
from contextops.core.builder import ContextBuilder, ROLE_LABELS
from contextops.core.compression_engine import CompressionEngine
from contextops.core.context_judging import LLMContextJudge
from contextops.core.prioritization import LLMEnhancedContextPrioritizer
from contextops.core.provenance import ProvenanceTracker
from contextops.core.registry import ContextRegistry
from contextops.core.task_analysis import LLMTaskAnalyzer
from contextops.llm.fake_client import FakeLLMClient


def build_demo_registry() -> ContextRegistry:
    return ContextRegistry(
        [
            ContextCandidate.create(
                id="rule_api_compat",
                type=ContextType.RULE,
                scope=ContextScope.PROJECT,
                category="api_contract",
                base_importance=0.95,
                recency=0.4,
                attention_role=AttentionRole.FRONT_ANCHOR,
                source_uri="docs/api_contract.md",
                content="Do not change the public payment API without an explicit migration note.",
            ),
            ContextCandidate.create(
                id="doc_payment_retry",
                type=ContextType.DOC,
                scope=ContextScope.PROJECT,
                category="payment_retry",
                base_importance=0.8,
                recency=0.6,
                attention_role=AttentionRole.MIDDLE_SUPPORT,
                source_uri="docs/payment_retry.md",
                attributes={"duplicate_score": 0.2},
                content=(
                    "Payment retries use exponential backoff and stop after three attempts. "
                    "Retryable errors include transient gateway timeouts and temporary network "
                    "failures. Non-retryable errors include invalid payment methods and explicit "
                    "authorization declines."
                ),
            ),
            ContextCandidate.create(
                id="conversation_old_retry_notes",
                type=ContextType.CONVERSATION,
                scope=ContextScope.SESSION,
                category="payment_retry",
                base_importance=0.55,
                recency=0.3,
                attention_role=AttentionRole.MIDDLE_SUPPORT,
                source_uri="conversation/session-042",
                attributes={"lifecycle_stage": "historical"},
                content=(
                    "Earlier discussion noted that retry behavior changed after a gateway "
                    "timeout incident. The notes are useful background but should not crowd "
                    "out current task state."
                ),
            ),
            ContextCandidate.create(
                id="state_latest_failure",
                type=ContextType.TASK_STATE,
                scope=ContextScope.TASK,
                category="test_failure",
                base_importance=0.9,
                recency=1.0,
                attention_role=AttentionRole.BACK_ANCHOR,
                source_uri="logs/test_failure.txt",
                content="test_retries_stop_after_three_attempts currently fails on attempt four.",
            ),
        ]
    )


def main() -> None:
    registry = build_demo_registry()
    task = "Fix payment retry logic without changing the public API."
    llm_client = FakeLLMClient()
    task_analyzer = LLMTaskAnalyzer(llm_client)
    task_analysis = task_analyzer.analyze(task)
    query = task_analyzer.build_query(
        task,
        scope=ContextScope.TASK,
        min_importance=0.5,
    )

    print("Task:")
    print(query.task)
    print()
    print("LLM task analysis:")
    print(f"- task_type: {task_analysis.task_type}")
    print(f"- domain: {task_analysis.domain}")
    print(f"- hard_constraints: {', '.join(task_analysis.hard_constraints)}")
    print(f"- needed_context_types: {', '.join(task_analysis.needed_context_types)}")
    print(f"- retrieval_queries: {', '.join(task_analysis.retrieval_queries)}")
    print()
    budget = ContextBudget(
        total_chars=360,
        role_budgets={
            AttentionRole.FRONT_ANCHOR: 140,
            AttentionRole.MIDDLE_SUPPORT: 160,
            AttentionRole.BACK_ANCHOR: 120,
        },
    )
    prioritizer = LLMEnhancedContextPrioritizer(LLMContextJudge(llm_client))
    builder = ContextBuilder(registry, BudgetManager(budget), prioritizer)
    bundle = builder.build(query)
    compressed_bundle = CompressionEngine().apply(bundle)
    ranked_context = prioritizer.rank(query, registry.search(query))
    print("Prioritized candidates:")
    for candidate in ranked_context:
        print(
            f"- {candidate.source_id}: score={candidate.final_score:.2f} "
            f"relevance={candidate.relevance_score:.2f} "
            f"reason={candidate.reason}"
        )
    print()
    print("Selected context sources:")
    for item in bundle.items:
        source = item.source
        print(
            f"- {source.id} | {item.candidate.metadata.type.value} | "
            f"{item.attention_role.value} | {source.source_uri}"
        )
    print()
    print("Attention-aware layout:")
    for role in ATTENTION_ROLE_ORDER:
        role_items = bundle.items_for_role(role)
        if not role_items:
            continue
        ids = ", ".join(item.source.id for item in role_items)
        print(f"- {ROLE_LABELS[role]}: {ids}")
    print()
    print("Budget decisions:")
    for item in compressed_bundle.items:
        status = "pending_compression" if item.action.value == "summarize" else "ready"
        if item.rendered_content is not None:
            status = "compressed"
        print(
            f"- {item.source.id}: {item.action.value} "
            f"({item.original_chars} -> {item.final_chars} chars) "
            f"status={status}. {item.budget_reason}"
        )
        if item.compression_reason:
            print(f"  compression: {item.compression_reason}")
    print()
    print("Rendered context bundle:")
    print(builder.render(compressed_bundle))
    print()
    print("Provenance trace:")
    for record in ProvenanceTracker().trace(compressed_bundle):
        print(
            f"- {record.source_id}: role={record.attention_role} "
            f"action={record.action} rendered={record.rendered} "
            f"source={record.source_uri}"
        )


if __name__ == "__main__":
    main()
