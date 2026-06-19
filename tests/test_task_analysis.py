import unittest

from contextops.core.task_analysis import LLMTaskAnalyzer
from contextops.core.models import ContextScope, ContextType
from contextops.llm.fake_client import FakeLLMClient


class LLMTaskAnalyzerTests(unittest.TestCase):
    def test_analyzes_payment_retry_task_into_context_needs(self) -> None:
        analyzer = LLMTaskAnalyzer(FakeLLMClient())

        analysis = analyzer.analyze(
            "Fix payment retry logic without changing the public API."
        )

        self.assertEqual("bug_fix", analysis.task_type)
        self.assertEqual("payment_retry", analysis.domain)
        self.assertIn("rule", analysis.needed_context_types)
        self.assertIn("task_state", analysis.needed_context_types)
        self.assertTrue(
            any("public payment API" in item for item in analysis.hard_constraints)
        )
        self.assertTrue(
            any("payment retry" in query for query in analysis.retrieval_queries)
        )

    def test_builds_context_query_from_task_analysis(self) -> None:
        analyzer = LLMTaskAnalyzer(FakeLLMClient())

        query = analyzer.build_query(
            "Fix payment retry logic without changing the public API.",
            scope=ContextScope.TASK,
            min_importance=0.5,
        )

        self.assertEqual(ContextScope.TASK, query.scope)
        self.assertIn(ContextType.RULE, query.types)
        self.assertIn(ContextType.TASK_STATE, query.types)
        self.assertEqual((), query.categories)
        self.assertEqual(0.5, query.min_importance)

    def test_rejects_invalid_json_response(self) -> None:
        class BadClient:
            def complete(self, prompt: str) -> str:
                return "not json"

        with self.assertRaises(ValueError):
            LLMTaskAnalyzer(BadClient()).analyze("Fix a bug.")


if __name__ == "__main__":
    unittest.main()
