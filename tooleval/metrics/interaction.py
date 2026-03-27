"""Interaction metrics: TRS, Forward RRS, TDI, Routing Entropy, Shapley."""

from __future__ import annotations

from collections import Counter
import math

import numpy as np
from scipy import stats

from ..schema import Trace


# ---------------------------------------------------------------------------
# Regression scores
# ---------------------------------------------------------------------------

def tool_regression_score(
    baseline_traces: list[Trace],
    perturbed_traces: list[Trace],
    tool_name: str,
) -> dict:
    """Compute Reverse Tool Regression Score for a specific tool.

    TRS = (TSA_perturbed - TSA_baseline) / TSA_baseline
    Negative values indicate regression.

    Args:
        baseline_traces: Traces from Step 1 (Existing Baseline).
        perturbed_traces: Traces from Step 3 (Reverse Check).
        tool_name: The tool to measure regression for.

    Returns:
        Dict with "value", "p_value", "significant" keys.
    """
    baseline_scores = _tool_correct_scores(baseline_traces, tool_name)
    perturbed_scores = _tool_correct_scores(perturbed_traces, tool_name)

    if not baseline_scores or not perturbed_scores:
        return {"value": 0.0, "p_value": 1.0, "significant": False}

    baseline_mean = float(np.mean(baseline_scores))
    perturbed_mean = float(np.mean(perturbed_scores))

    if baseline_mean == 0:
        trs = 0.0
    else:
        trs = (perturbed_mean - baseline_mean) / baseline_mean

    # Paired t-test (only if we have matched samples)
    n = min(len(baseline_scores), len(perturbed_scores))
    if n >= 2:
        _, p_value = stats.ttest_rel(baseline_scores[:n], perturbed_scores[:n])
        p_value = float(p_value)
    else:
        p_value = 1.0

    return {"value": trs, "p_value": p_value, "significant": p_value < 0.05}


def forward_regression_score(
    new_baseline_traces: list[Trace],
    forward_traces: list[Trace],
    tool_name: str,
) -> dict:
    """Compute Forward RRS for the new tool.

    Forward RRS = (forward_score - new_baseline_score) / new_baseline_score
    Negative values mean existing tools degraded the new tool.

    Args:
        new_baseline_traces: Traces from Step 2 (New Tool Baseline).
        forward_traces: Traces from Step 4 (Forward Check).
        tool_name: The new tool being tested.

    Returns:
        Dict with "value", "p_value", "significant" keys.
    """
    baseline_scores = _tool_correct_scores(new_baseline_traces, tool_name)
    forward_scores = _tool_correct_scores(forward_traces, tool_name)

    if not baseline_scores or not forward_scores:
        return {"value": 0.0, "p_value": 1.0, "significant": False}

    baseline_mean = float(np.mean(baseline_scores))
    forward_mean = float(np.mean(forward_scores))

    if baseline_mean == 0:
        frs = 0.0
    else:
        frs = (forward_mean - baseline_mean) / baseline_mean

    n = min(len(baseline_scores), len(forward_scores))
    if n >= 2:
        _, p_value = stats.ttest_rel(baseline_scores[:n], forward_scores[:n])
        p_value = float(p_value)
    else:
        p_value = 1.0

    return {"value": frs, "p_value": p_value, "significant": p_value < 0.05}


# ---------------------------------------------------------------------------
# Tool Dominance Index
# ---------------------------------------------------------------------------

def tool_dominance_index(
    baseline_traces: list[Trace],
    perturbed_traces: list[Trace],
) -> dict[str, float]:
    """Compute Tool Dominance Index for each existing tool.

    Measures the drop in invocation rate for existing tools after adding
    the new tool. TDI > 0 indicates starvation.

    Returns:
        Dict mapping tool_name -> TDI value.
    """
    baseline_rates = _invocation_rates(baseline_traces)
    perturbed_rates = _invocation_rates(perturbed_traces)

    tdi: dict[str, float] = {}
    for tool, base_rate in baseline_rates.items():
        pert_rate = perturbed_rates.get(tool, 0.0)
        tdi[tool] = base_rate - pert_rate  # positive = starvation

    return tdi


# ---------------------------------------------------------------------------
# Routing Entropy
# ---------------------------------------------------------------------------

def routing_entropy(traces: list[Trace]) -> float:
    """Compute Shannon entropy of the tool invocation distribution.

    High entropy = confused routing (uniform across tools).
    Low entropy = decisive routing (concentrated on few tools).
    """
    tool_counts: Counter[str] = Counter()
    total = 0

    for trace in traces:
        for tc in trace.tool_calls:
            tool_counts[tc.tool_name] += 1
            total += 1

    if total == 0:
        return 0.0

    entropy = 0.0
    for count in tool_counts.values():
        p = count / total
        if p > 0:
            entropy -= p * math.log2(p)

    return entropy


# ---------------------------------------------------------------------------
# Shapley Interaction Index
# ---------------------------------------------------------------------------

def shapley_interaction_index(
    quality_both: float,
    quality_tool_a: float,
    quality_tool_b: float,
    quality_baseline: float,
) -> float:
    """Compute the Shapley Interaction Index for a tool pair.

    SII(a, b) = Q(a+b) - Q(a) - Q(b) + Q(baseline)

    A negative SII means the tools interact destructively — their combined
    effect is worse than predicted from individual effects.

    Args:
        quality_both: Quality score with both tools active.
        quality_tool_a: Quality score with only tool A added.
        quality_tool_b: Quality score with only tool B added.
        quality_baseline: Quality score with neither tool (baseline).

    Returns:
        SII value. Negative = destructive interaction.
    """
    return quality_both - quality_tool_a - quality_tool_b + quality_baseline


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _tool_correct_scores(traces: list[Trace], tool_name: str) -> list[float]:
    """Extract binary tool-correct scores for traces targeting a specific tool."""
    scores: list[float] = []
    for t in traces:
        if t.expected_tool == tool_name:
            actual_tools = {tc.tool_name for tc in t.tool_calls}
            scores.append(1.0 if tool_name in actual_tools else 0.0)
    return scores


def _invocation_rates(traces: list[Trace]) -> dict[str, float]:
    """Compute invocation rate per tool (fraction of traces invoking each tool)."""
    if not traces:
        return {}

    tool_counts: Counter[str] = Counter()
    for trace in traces:
        tools_used = {tc.tool_name for tc in trace.tool_calls}
        for t in tools_used:
            tool_counts[t] += 1

    n = len(traces)
    return {tool: count / n for tool, count in tool_counts.items()}
