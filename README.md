# ToolEval

A framework for evaluating tool call quality in LLM agents. Most agent benchmarks measure final-answer accuracy and stop there. ToolEval evaluates the **process**: did the agent pick the right tool, pass correct parameters, compose calls in the right order, and recover gracefully when things go wrong?

## The Problem

1. **Pass/fail misses process quality.** An agent can arrive at the correct answer through the wrong tools. Task success alone doesn't distinguish efficient tool use from lucky outcomes.

2. **New tools cause silent regressions.** Adding a new tool to an agent's toolkit can degrade performance on existing tasks. The new tool description competes for attention, confuses routing, or starves existing tools of invocations.

## Four-Step Evaluation Pipeline

ToolEval uses a bidirectional regression pipeline:

| Step | Configuration | Eval Set | Purpose |
|------|--------------|----------|---------|
| 1. Existing Baseline | Existing tools only | Existing tasks | Ground truth for existing tools |
| 2. New Tool Baseline | New tool only | New tool tasks | Ground truth for the new tool in isolation |
| 3. Reverse Check | All tools combined | Existing tasks | Did the new tool regress existing tools? |
| 4. Forward Check | All tools combined | New tool tasks | Did existing tools degrade the new tool? |

**Step 2 is the key addition** over simpler 3-step pipelines. Without an isolated baseline for the new tool, you can't compute Forward RRS — you can't tell whether the new tool underperforms because it's bad, or because existing tools are interfering with it.

## Metrics

### Core Metrics
- **Tool Selection Accuracy (TSA):** Did the agent invoke the correct tool?
- **Parameter Accuracy:** Were the arguments correct?
- **Task Success Rate:** Did the final answer match the gold answer?

### Regression Metrics
- **Reverse RRS:** `(score_step3 - score_step1) / score_step1` — did the new tool hurt existing tools?
- **Forward RRS:** `(score_step4 - score_step2) / score_step2` — did existing tools hurt the new tool?
- **Pass-to-Fail Flip Counts:** Binary regression detection in both directions.

### Interaction Metrics
- **Tool Dominance Index (TDI):** Measures invocation starvation.
- **Routing Entropy:** Shannon entropy of the tool invocation distribution.
- **Shapley Interaction Index (SII):** Non-linear pairwise interaction effects.

### LLM-as-Judge (4 dimensions, scored independently)
- Synthesis Quality, Capability Bleed, Graceful Absence, Routing Justification

### Failure Taxonomy
Every incorrect tool call is classified: Tool Hallucination, Wrong Tool, Parameter Fabrication, Composition Error, Recovery Failure, Premature Termination.

## Quick Start

```bash
pip install -e ".[dev]"
tooleval
```

This runs the full pipeline with mock tools and 48 benchmark tasks, no API keys needed.

### Options

```bash
tooleval --seed 42 --noise 0.1 --fail-rate 0.05 --output report.json
```

- `--new-tool`: Tool under test (default: `calendar_lookup`)
- `--seed`: Random seed for reproducibility
- `--noise`: Agent routing noise rate (0.0-1.0)
- `--fail-rate`: Tool failure simulation rate
- `--output`: Save JSON report to file
- `--quiet`: Suppress text report

### As a library

```python
from tooleval import EvalPipeline
from tooleval.tools import TOOL_REGISTRY, EXISTING_TOOLS
from tooleval.tasks import EXISTING_TASKS, NEW_TOOL_TASKS

pipeline = EvalPipeline(
    existing_tools=[TOOL_REGISTRY[t] for t in EXISTING_TOOLS],
    new_tool=TOOL_REGISTRY["calendar_lookup"],
    existing_tasks=EXISTING_TASKS,
    new_tool_tasks=NEW_TOOL_TASKS,
)
report = pipeline.run()

# Access metrics
for tool, metrics in report.core.items():
    print(f"{tool}: TSA={metrics.tool_selection_accuracy:.1%}")

print(f"Reverse RRS: {report.regression.reverse_rrs}")
print(f"Forward RRS: {report.regression.forward_rrs}")
```

## Stack

Python, NumPy, SciPy

## Running Tests

```bash
pytest
```
