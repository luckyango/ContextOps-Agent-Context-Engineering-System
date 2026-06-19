# ContextOps: Attention-Aware Context Engineering for AI Agents

ContextOps is a context engineering system for building auditable, budget-aware,
Lost-in-the-Middle-resistant context bundles for LLM agents.

The project focuses on the engineering layer between raw project knowledge and
the final context window:

- source/metadata separation so raw context content is not mixed with task-specific policy signals
- source registration for rules, docs, memory, task state, tool results, and conversations
- metadata-aware context retrieval
- context prioritization beyond raw similarity
- LLM-backed candidate judging for task-specific relevance and importance
- budget-aware context construction
- attention-aware layout optimization
- compression policies and deterministic extractive compression
- provenance tracking for every context bundle item
- LLM-backed task analysis for context needs and retrieval planning
- deterministic evaluation demos for comparing context strategies

## Current Milestone

The current version separates raw `ContextSource` content from static
`ContextMetadata`, combines them as `ContextCandidate` objects, builds an attention-aware
front/middle/back context bundle, plans budget-driven compression actions, and
execute deterministic extractive compression for items marked `summarize`.
It also emits provenance records that trace each rendered context item back to
its source, layout role, budget decision, and compression result.
The evaluation lab compares strategies with deterministic checks for required
sources, attention-aware placement, budget limits, and provenance availability.
The prioritization engine ranks context candidates with a policy that combines
lexical relevance, importance, recency, scope fit, attention-role boosts, and
duplicate penalties.
The AI context intelligence layer starts with an LLM-backed task analyzer that
turns a raw task into hard constraints, success criteria, needed context types,
risk keywords, and retrieval queries. Tests use a deterministic fake LLM client
so local validation stays stable while the architecture is ready for a real LLM
client. The same LLM interface now powers context candidate judging, so ranking
can use model-estimated relevance, task importance, inclusion decisions, and
recommended attention placement instead of relying only on lexical overlap.
The build demo now routes the task through the LLM task analyzer before registry
search, then uses LLM-backed candidate judging during prioritization.

## Compression Boundary

The Budget Manager and Compression Policy produce a compression plan. They decide
whether each context item should be kept, summarized, or dropped, and record the
reason. The Compression Engine executes `summarize` actions. The first engine is
deterministic and extractive so tests and demos remain stable; an LLM-backed
summarizer can be added behind the same interface later.

## Local Validation

```bash
python -m unittest discover tests
python examples/build_context_demo.py
python examples/eval_demo.py
python examples/ai_task_analysis_demo.py
```
