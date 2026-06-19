import unittest

from contextops.core.builder import ContextBuilder
from contextops.core.models import (
    AttentionRole,
    ContextQuery,
    ContextScope,
    ContextCandidate,
    ContextType,
)
from contextops.core.registry import ContextRegistry


class ContextBuilderTests(unittest.TestCase):
    def test_build_places_sources_by_attention_role(self) -> None:
        registry = ContextRegistry(
            [
                ContextCandidate.create(
                    id="rule",
                    type=ContextType.RULE,
                    content="Do not change the public API.",
                    scope=ContextScope.PROJECT,
                    base_importance=0.9,
                ),
                ContextCandidate.create(
                    id="doc",
                    type=ContextType.DOC,
                    content="Retry policy background.",
                    scope=ContextScope.PROJECT,
                    base_importance=0.8,
                ),
                ContextCandidate.create(
                    id="failure",
                    type=ContextType.TASK_STATE,
                    content="The retry test is failing.",
                    scope=ContextScope.TASK,
                    base_importance=0.85,
                ),
            ]
        )

        bundle = ContextBuilder(registry).build(
            ContextQuery(task="Fix retry behavior.", scope=ContextScope.TASK)
        )

        placements = {item.source.id: item.attention_role for item in bundle.items}
        self.assertEqual(AttentionRole.FRONT_ANCHOR, placements["rule"])
        self.assertEqual(AttentionRole.MIDDLE_SUPPORT, placements["doc"])
        self.assertEqual(AttentionRole.BACK_ANCHOR, placements["failure"])

    def test_render_outputs_front_middle_back_order(self) -> None:
        registry = ContextRegistry(
            [
                ContextCandidate.create(
                    id="failure",
                    type=ContextType.TASK_STATE,
                    content="Latest failure.",
                    scope=ContextScope.TASK,
                    base_importance=0.9,
                ),
                ContextCandidate.create(
                    id="rule",
                    type=ContextType.RULE,
                    content="Critical rule.",
                    scope=ContextScope.PROJECT,
                    base_importance=0.95,
                ),
            ]
        )

        bundle = ContextBuilder(registry).build(
            ContextQuery(task="Fix the issue.", scope=ContextScope.TASK)
        )
        rendered = ContextBuilder(registry).render(bundle)

        self.assertLess(rendered.index("# Front Anchor"), rendered.index("# Back Anchor"))
        self.assertIn("- [rule] action=keep Critical rule.", rendered)
        self.assertIn("- [failure] action=keep Latest failure.", rendered)


if __name__ == "__main__":
    unittest.main()
