"""Demo LLM-backed task analysis with a deterministic fake client."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from contextops.core.task_analysis import LLMTaskAnalyzer
from contextops.core.models import ContextScope
from contextops.llm.fake_client import FakeLLMClient


def main() -> None:
    task = "Fix payment retry logic without changing the public API."
    analyzer = LLMTaskAnalyzer(FakeLLMClient())
    analysis = analyzer.analyze(task)
    query = analyzer.build_query(task, scope=ContextScope.TASK, min_importance=0.5)

    print("Task analysis:")
    print(f"- task_type: {analysis.task_type}")
    print(f"- domain: {analysis.domain}")
    print(f"- hard_constraints: {', '.join(analysis.hard_constraints)}")
    print(f"- success_criteria: {', '.join(analysis.success_criteria)}")
    print(f"- needed_context_types: {', '.join(analysis.needed_context_types)}")
    print(f"- retrieval_queries: {', '.join(analysis.retrieval_queries)}")
    print("Derived context query:")
    print(f"- types: {', '.join(context_type.value for context_type in query.types)}")
    categories = ", ".join(query.categories) if query.categories else "(not constrained)"
    print(f"- categories: {categories}")
    print(f"- min_importance: {query.min_importance}")


if __name__ == "__main__":
    main()
