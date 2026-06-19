import unittest

from contextops.core.context_judging import LLMContextJudge
from contextops.core.models import ContextCandidate, ContextQuery, ContextType
from contextops.core.prioritization import LLMEnhancedContextPrioritizer
from contextops.llm.fake_client import FakeLLMClient


class LLMContextJudgeTests(unittest.TestCase):
    def test_judges_hard_constraint_as_front_anchor(self) -> None:
        candidate = ContextCandidate.create(
            id="rule_api_compat",
            type=ContextType.RULE,
            content="Do not change the public payment API without a migration note.",
        )
        query = ContextQuery(
            task="Fix payment retry logic without changing the public API."
        )

        judgment = LLMContextJudge(FakeLLMClient()).judge(query, candidate)

        self.assertTrue(judgment.should_include)
        self.assertEqual("front_anchor", judgment.recommended_attention_role.value)
        self.assertGreater(judgment.task_importance, 0.9)

    def test_llm_enhanced_prioritizer_uses_model_judgment(self) -> None:
        rule = ContextCandidate.create(
            id="rule_api_compat",
            type=ContextType.RULE,
            content="Do not change the public payment API without a migration note.",
            base_importance=0.5,
        )
        doc = ContextCandidate.create(
            id="doc_payment_retry",
            type=ContextType.DOC,
            content="Payment retries use exponential backoff.",
            base_importance=0.8,
        )
        query = ContextQuery(
            task="Fix payment retry logic without changing the public API."
        )

        ranked = LLMEnhancedContextPrioritizer(
            LLMContextJudge(FakeLLMClient())
        ).rank(query, [doc, rule])

        self.assertEqual("rule_api_compat", ranked[0].source_id)
        self.assertIn("LLM judge", ranked[0].reason)


if __name__ == "__main__":
    unittest.main()
