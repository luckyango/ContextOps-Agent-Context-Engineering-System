# ContextOps: AI-Aware Context Engineering for LLM Agents

ContextOps is an AI-aware context engineering system for building auditable,
budget-aware, Lost-in-the-Middle-resistant context bundles for LLM agents.

Instead of treating the context window as a flat prompt buffer, ContextOps
models context as a decision pipeline: understand the task, retrieve broad
candidates, judge their value, decide where they belong in the context window,
control budget pressure, compress lower-priority material, and trace every
decision back to its source.

## Why This Project

LLM agents often fail not because the answer is unavailable, but because the
right information is missing, buried in the middle of a long prompt, compressed
badly, or mixed with stale context. ContextOps explores the engineering layer
between raw project knowledge and the final prompt sent to an agent.

The system focuses on:

- LLM-backed task analysis for hard constraints, success criteria, and context needs
- source/metadata separation so raw context is not mixed with task-specific policy
- broad candidate retrieval from rules, docs, memory, task state, tool results, and conversations
- LLM-backed context candidate judging beyond raw lexical similarity
- attention-aware front/middle/back layout inspired by Lost in the Middle
- budget-aware keep/summarize/drop planning
- deterministic compression execution for stable local demos and tests
- provenance tracing from source to rendered context bundle
- evaluation comparing a baseline with an engineered context strategy

## Architecture

```mermaid
flowchart TD
    A["User / Agent Task"] --> B["LLMTaskAnalyzer"]
    B --> B1["TaskAnalysis<br/>task_type, domain<br/>hard_constraints<br/>success_criteria<br/>needed_context_types<br/>risk_keywords<br/>retrieval_queries"]
    B1 --> C["ContextQuery<br/>scope + broad source types<br/>no hard domain/category filter"]

    subgraph Sources["Context Source Layer"]
        S1["ContextSource<br/>raw content + source_uri"]
        S2["ContextMetadata<br/>type, scope, category<br/>base_importance, recency<br/>suggested attention role"]
        S3["ContextCandidate<br/>Source + Metadata"]
    end

    C --> R["ContextRegistry<br/>metadata-aware broad candidate retrieval"]
    S3 --> R
    R --> J["LLMContextJudge"]
    J --> J1["ContextJudgment<br/>relevance<br/>task_importance<br/>should_include<br/>recommended_attention_role<br/>reason"]
    J1 --> P["LLMEnhancedContextPrioritizer<br/>LLM judgment + deterministic guardrails"]
    P --> K["Ranked Context Candidates"]

    K --> L["ContextBuilder<br/>attention-aware layout"]
    L --> F["Front Anchor<br/>hard constraints<br/>critical rules"]
    L --> M["Middle Support<br/>docs, old conversation<br/>compressible evidence"]
    L --> E["Back Anchor<br/>latest task state<br/>recent tool results"]

    F --> BUD["BudgetManager"]
    M --> BUD
    E --> BUD
    BUD --> CP["CompressionPolicy<br/>budget_pressure<br/>middle_zone<br/>lifecycle<br/>duplicate<br/>source_type"]
    CP --> CE["CompressionEngine<br/>deterministic extractive compression"]
    CE --> OUT["Rendered ContextBundle"]

    OUT --> PR["ProvenanceTracker<br/>source -> selected -> placed -> budgeted -> compressed -> rendered"]
    OUT --> EV["EvaluationLab<br/>required sources<br/>front-anchor placement<br/>budget<br/>provenance"]
```

## Current Pipeline

For the demo task:

```text
Fix payment retry logic without changing the public API.
```

ContextOps runs this flow:

1. `LLMTaskAnalyzer` turns the raw task into structured context needs:
   - task type: `bug_fix`
   - domain: `payment_retry`
   - hard constraint: preserve the public payment API
   - needed source types: rules, docs, task state, conversation
   - retrieval queries for retry behavior, API compatibility, and failing tests

2. `ContextRegistry` retrieves broad candidates from registered context material.
   It intentionally avoids hard-filtering by domain/category so that a
   `payment_retry` task does not accidentally drop an `api_contract` rule.

3. `LLMContextJudge` evaluates each candidate for the current task:
   - relevance
   - task importance
   - inclusion decision
   - recommended attention placement
   - explanation

4. `LLMEnhancedContextPrioritizer` combines model judgment with deterministic
   guardrails such as scope fit, duplicate penalty, and baseline metadata.

5. `ContextBuilder` creates a Lost-in-the-Middle-aware layout:
   - Front Anchor: hard constraints and durable rules
   - Middle Support: background docs and historical notes
   - Back Anchor: latest task state and recent failures

6. `BudgetManager` and `CompressionPolicy` decide whether each item should be
   kept, summarized, or dropped.

7. `CompressionEngine` executes deterministic extractive compression for items
   marked `summarize`.

8. `ProvenanceTracker` records how every rendered item moved through the
   pipeline.

9. `EvaluationLab` compares baseline context construction against the engineered
   attention-aware compressed strategy.

## Data Model

ContextOps separates raw content from selection policy:

```text
ContextSource
  Raw content and source URI only.

ContextMetadata
  Static source description: type, scope, category, base importance, recency,
  suggested attention role, and attributes.

ContextCandidate
  Source + Metadata. This is the object retrieved, judged, ranked, and passed
  through the context pipeline.

ContextBundleItem
  A task-specific plan for a candidate: attention role, budget action,
  compression result, and rendering state.
```

This matters because the same source can be useful in different ways depending
on the task. A public API contract may be background context for one task, but a
front-anchor hard constraint for another.

## Example Output

```text
Prioritized candidates:
- rule_api_compat: score=0.85 relevance=0.72
  reason=LLM judge: Contains the hard public API compatibility constraint.
- state_latest_failure: score=0.83 relevance=0.70
  reason=LLM judge: Contains the latest failing test state.
- doc_payment_retry: score=0.76 relevance=0.88
  reason=LLM judge: Explains retry policy and stop conditions.

Attention-aware layout:
- Front Anchor: rule_api_compat
- Middle Support: doc_payment_retry, conversation_old_retry_notes
- Back Anchor: state_latest_failure

Budget decisions:
- rule_api_compat: keep (72 -> 72 chars)
- doc_payment_retry: summarize (244 -> 70 chars)
- conversation_old_retry_notes: summarize (163 -> 79 chars)
- state_latest_failure: keep (71 -> 71 chars)
```

Evaluation demo:

```text
Strategy                     Pass   Chars   Checks
---------------------------  -----  ------  -------------------------------
baseline                     FAIL   0       1/4
attention_aware_compressed   PASS   292     4/4
```

## Project Structure

```text
contextops/
  core/
    models.py              # ContextSource, ContextMetadata, ContextCandidate, ContextBundle
    task_analysis.py       # LLM-backed task analysis
    registry.py            # metadata-aware candidate retrieval
    context_judging.py     # LLM-backed candidate judging
    prioritization.py      # deterministic and LLM-enhanced ranking
    builder.py             # front/middle/back context layout
    budgeting.py           # keep/summarize/drop budget decisions
    compression.py         # compression policy triggers
    compression_engine.py  # deterministic extractive compression
    provenance.py          # source-to-rendered-context trace records
    evaluation.py          # deterministic evaluation harness
  llm/
    base.py                # LLM client protocol
    fake_client.py         # deterministic fake LLM for tests and demos
examples/
  build_context_demo.py
  eval_demo.py
  ai_task_analysis_demo.py
tests/
```

## Local Validation

```bash
python -m unittest discover tests
python examples/build_context_demo.py
python examples/eval_demo.py
python examples/ai_task_analysis_demo.py
```

## Roadmap

- Add an LLM-backed semantic compressor behind the existing compression interface
- Add missing-context detection that asks what files, tests, or tool results are still needed
- Add model-in-the-loop evaluation where the final context bundle is sent to an LLM and judged against task success criteria
- Add ChromaDB-backed semantic retrieval while keeping SQLite or structured storage as the source of truth
