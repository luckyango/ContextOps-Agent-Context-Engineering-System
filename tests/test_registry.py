import unittest

from contextops.core.models import ContextQuery, ContextScope, ContextCandidate, ContextType
from contextops.core.registry import ContextRegistry


class ContextRegistryTests(unittest.TestCase):
    def test_search_filters_by_scope_and_importance(self) -> None:
        registry = ContextRegistry(
            [
                ContextCandidate.create(
                    id="global_rule",
                    type=ContextType.RULE,
                    content="Always cite sources.",
                    scope=ContextScope.GLOBAL,
                    base_importance=0.9,
                ),
                ContextCandidate.create(
                    id="task_state",
                    type=ContextType.TASK_STATE,
                    content="Latest test failed.",
                    scope=ContextScope.TASK,
                    base_importance=0.8,
                    recency=1.0,
                ),
                ContextCandidate.create(
                    id="low_value_doc",
                    type=ContextType.DOC,
                    content="Old background note.",
                    scope=ContextScope.PROJECT,
                    base_importance=0.2,
                ),
            ]
        )

        results = registry.search(
            ContextQuery(
                task="Fix the failing test.",
                scope=ContextScope.TASK,
                min_importance=0.75,
            )
        )

        self.assertEqual(["global_rule", "task_state"], [source.id for source in results])

    def test_task_scope_can_see_project_context(self) -> None:
        registry = ContextRegistry(
            [
                ContextCandidate.create(
                    id="project_doc",
                    type=ContextType.DOC,
                    content="Payment retry design.",
                    scope=ContextScope.PROJECT,
                    base_importance=0.8,
                )
            ]
        )

        results = registry.search(
            ContextQuery(task="Fix payment retry logic.", scope=ContextScope.TASK)
        )

        self.assertEqual(["project_doc"], [source.id for source in results])

    def test_add_rejects_duplicate_ids(self) -> None:
        source = ContextCandidate.create(
            id="rule",
            type=ContextType.RULE,
            content="Keep constraints visible.",
        )
        registry = ContextRegistry([source])

        with self.assertRaises(ValueError):
            registry.add(source)


if __name__ == "__main__":
    unittest.main()
