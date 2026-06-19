# ContextOps: Attention-Aware Context Engineering for AI Agents

ContextOps is a context engineering system for building auditable, budget-aware,
Lost-in-the-Middle-resistant context bundles for LLM agents.

The project focuses on the engineering layer between raw project knowledge and
the final context window:

- source registration for rules, docs, memory, task state, tool results, and conversations
- metadata-aware context retrieval
- context prioritization beyond raw similarity
- budget-aware context construction
- attention-aware layout optimization
- compression policies and deterministic extractive compression
- provenance tracking for every context bundle item
- deterministic evaluation demos for comparing context strategies

## Current Milestone

The current version can register context sources, build an attention-aware
front/middle/back context bundle, plan budget-driven compression actions, and
execute deterministic extractive compression for items marked `summarize`.
It also emits provenance records that trace each rendered context item back to
its source, layout role, budget decision, and compression result.
The evaluation lab compares strategies with deterministic checks for required
sources, attention-aware placement, budget limits, and provenance availability.
The prioritization engine ranks context candidates with a policy that combines
lexical relevance, importance, recency, scope fit, attention-role boosts, and
duplicate penalties.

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
```
