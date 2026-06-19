"""Compare deterministic context engineering strategies."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from build_context_demo import build_demo_registry

from contextops.core.budgeting import BudgetManager, ContextBudget
from contextops.core.builder import ContextBuilder
from contextops.core.compression_engine import CompressionEngine
from contextops.core.context_judging import LLMContextJudge
from contextops.core.evaluation import ContextEvaluator, EvaluationScenario
from contextops.core.models import AttentionRole, ContextBundle, ContextScope
from contextops.core.prioritization import LLMEnhancedContextPrioritizer
from contextops.core.task_analysis import LLMTaskAnalyzer
from contextops.llm.fake_client import FakeLLMClient


def build_baseline_bundle(task: str) -> ContextBundle:
    return ContextBundle(task=task, items=())


def main() -> None:
    task = "Fix payment retry logic without changing the public API."
    scenario = EvaluationScenario(
        name="payment_retry_api_safety",
        task=task,
        required_source_ids=(
            "rule_api_compat",
            "doc_payment_retry",
            "state_latest_failure",
        ),
        front_anchor_source_ids=("rule_api_compat",),
        max_total_chars=300,
    )
    llm_client = FakeLLMClient()
    query = LLMTaskAnalyzer(llm_client).build_query(
        task,
        scope=ContextScope.TASK,
        min_importance=0.5,
    )
    registry = build_demo_registry()

    budget = ContextBudget(
        total_chars=360,
        role_budgets={
            AttentionRole.FRONT_ANCHOR: 140,
            AttentionRole.MIDDLE_SUPPORT: 160,
            AttentionRole.BACK_ANCHOR: 120,
        },
    )

    budgeted_builder = ContextBuilder(
        registry,
        BudgetManager(budget),
        LLMEnhancedContextPrioritizer(LLMContextJudge(llm_client)),
    )
    budgeted_bundle = budgeted_builder.build(query)
    compressed_bundle = CompressionEngine().apply(budgeted_bundle)

    evaluator = ContextEvaluator()
    results = [
        evaluator.evaluate(
            scenario,
            "baseline",
            build_baseline_bundle(task),
        ),
        evaluator.evaluate(
            scenario,
            "attention_aware_compressed",
            compressed_bundle,
        ),
    ]

    print("Evaluation scenario:")
    print(f"- {scenario.name}")
    print()
    print("Strategy comparison:")
    print("Strategy                     Pass   Chars   Checks")
    print("---------------------------  -----  ------  -------------------------------")
    for result in results:
        status = "PASS" if result.passed else "FAIL"
        passed_checks = sum(1 for passed in result.checks.values() if passed)
        total_checks = len(result.checks)
        print(
            f"{result.strategy:<27}  {status:<5}  "
            f"{result.total_chars:<6}  {passed_checks}/{total_checks}"
        )
        for note in result.notes:
            print(f"  - {note}")


if __name__ == "__main__":
    main()
