"""Deterministic LLM client for tests and local demos."""

from __future__ import annotations

import json


class FakeLLMClient:
    """Returns canned structured responses keyed by prompt content."""

    def complete(self, prompt: str) -> str:
        prompt_lower = prompt.lower()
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
