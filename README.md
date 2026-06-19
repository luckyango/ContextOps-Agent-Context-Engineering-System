# ContextOps: Attention-Aware Context Engineering for AI Agents

ContextOps is a context engineering system for building auditable, budget-aware,
Lost-in-the-Middle-resistant context bundles for LLM agents.

The project focuses on the engineering layer between raw project knowledge and
the final context window:

- source registration for rules, docs, memory, task state, tool results, and conversations
- metadata-aware context retrieval
- budget-aware context construction
- attention-aware layout optimization
- compression policies for long, stale, duplicated, or middle-zone context
- provenance tracking for every context bundle item
- deterministic evaluation demos for comparing context strategies

## Current Milestone

Milestone 1 adds the core source registry and data model. It gives later modules
a typed foundation for selecting, scoring, laying out, and auditing context.

## Compression Boundary

The Budget Manager and Compression Policy produce a compression plan. They decide
whether each context item should be kept, summarized, or dropped, and record the
reason. They do not call an LLM or rewrite the text yet. A later Compression
Engine will execute `summarize` actions with deterministic and LLM-backed
summarizers.

## Local Validation

```bash
python -m unittest discover tests
python examples/build_context_demo.py
```
