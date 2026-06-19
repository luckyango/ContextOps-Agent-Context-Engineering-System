"""Deterministic LLM client for tests and local demos."""

from __future__ import annotations

import json


class FakeLLMClient:
    """Returns canned structured responses keyed by prompt content."""

    def complete(self, prompt: str) -> str:
        prompt_lower = prompt.lower()
        if "context candidate judge" in prompt_lower:
            if "source id: rule_api_compat" in prompt_lower:
                return json.dumps(
                    {
                        "source_id": "rule_api_compat",
                        "relevance": 0.72,
                        "task_importance": 0.98,
                        "recommended_attention_role": "front_anchor",
                        "should_include": True,
                        "reason": "Contains the hard public API compatibility constraint.",
                    }
                )
            if "source id: state_latest_failure" in prompt_lower:
                return json.dumps(
                    {
                        "source_id": "state_latest_failure",
                        "relevance": 0.70,
                        "task_importance": 0.92,
                        "recommended_attention_role": "back_anchor",
                        "should_include": True,
                        "reason": "Contains the latest failing test state.",
                    }
                )
            if "source id: doc_payment_retry" in prompt_lower:
                return json.dumps(
                    {
                        "source_id": "doc_payment_retry",
                        "relevance": 0.88,
                        "task_importance": 0.78,
                        "recommended_attention_role": "middle_support",
                        "should_include": True,
                        "reason": "Explains retry policy and stop conditions.",
                    }
                )
            return json.dumps(
                {
                    "source_id": "unknown",
                    "relevance": 0.35,
                    "task_importance": 0.35,
                    "recommended_attention_role": "middle_support",
                    "should_include": True,
                    "reason": "Useful supporting context.",
                }
            )

        if "payment retry" in prompt_lower and "public api" in prompt_lower:
            return json.dumps(
                {
                    "task_type": "bug_fix",
                    "domain": "payment_retry",
                    "hard_constraints": [
                        "Do not change the public payment API without an explicit migration note."
                    ],
                    "success_criteria": [
                        "Retry logic stops after three attempts.",
                        "Public payment API compatibility is preserved.",
                        "Latest failing retry test is addressed.",
                    ],
                    "needed_context_types": [
                        "rule",
                        "doc",
                        "task_state",
                        "conversation",
                    ],
                    "risk_keywords": [
                        "public API",
                        "migration note",
                        "three attempts",
                        "retry",
                    ],
                    "retrieval_queries": [
                        "payment retry stop after three attempts",
                        "public payment API compatibility migration note",
                        "latest failing retry test",
                    ],
                }
            )

        return json.dumps(
            {
                "task_type": "unknown",
                "domain": "general",
                "hard_constraints": [],
                "success_criteria": [],
                "needed_context_types": ["doc"],
                "risk_keywords": [],
                "retrieval_queries": [prompt[:80]],
            }
        )
