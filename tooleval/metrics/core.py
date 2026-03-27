"""Core evaluation metrics: TSA, parameter accuracy, task success rate."""

from __future__ import annotations

import numpy as np

from ..schema import Trace, Task


def tool_selection_accuracy(
    traces: list[Trace],
    tasks: list[Task],
    tool_name: str | None = None,
) -> float:
    """Compute Tool Selection Accuracy.

    Binary per task: did the agent invoke the correct tool? For multi-tool
    tasks, uses set intersection (at least one expected tool was called).

    Args:
        traces: Execution traces to evaluate.
        tasks: Reference tasks with expected tool calls.
        tool_name: If provided, filter to tasks where this tool is expected.

    Returns:
        Accuracy score between 0.0 and 1.0.
    """
    task_map = {t.task_id: t for t in tasks}
    scores: list[float] = []

    for trace in traces:
        task = task_map.get(trace.task_id)
        if task is None:
            continue

        expected_tools = {e.tool for e in task.expected_tool_calls}
        if tool_name and tool_name not in expected_tools:
            continue

        actual_tools = {tc.tool_name for tc in trace.tool_calls}
        correct = bool(expected_tools & actual_tools)
        scores.append(1.0 if correct else 0.0)

    return float(np.mean(scores)) if scores else 0.0


def tool_selection_f1(
    traces: list[Trace],
    tasks: list[Task],
) -> dict[str, float]:
    """Compute precision, recall, F1 over expected tool sets.

    For multi-tool tasks, measures how completely the agent covered the
    expected tool set.

    Returns:
        Dict with keys "precision", "recall", "f1".
    """
    task_map = {t.task_id: t for t in tasks}
    precisions: list[float] = []
    recalls: list[float] = []

    for trace in traces:
        task = task_map.get(trace.task_id)
        if task is None:
            continue

        expected = {e.tool for e in task.expected_tool_calls}
        actual = {tc.tool_name for tc in trace.tool_calls}

        if not actual:
            precisions.append(0.0)
            recalls.append(0.0)
            continue

        tp = len(expected & actual)
        precisions.append(tp / len(actual) if actual else 0.0)
        recalls.append(tp / len(expected) if expected else 0.0)

    avg_p = float(np.mean(precisions)) if precisions else 0.0
    avg_r = float(np.mean(recalls)) if recalls else 0.0
    f1 = 2 * avg_p * avg_r / (avg_p + avg_r) if (avg_p + avg_r) > 0 else 0.0

    return {"precision": avg_p, "recall": avg_r, "f1": f1}


def parameter_accuracy(
    traces: list[Trace],
    tasks: list[Task],
) -> float:
    """Compute parameter accuracy across all tool calls.

    Per call: were the arguments correct? Exact match for categorical,
    tolerance-based for numeric.

    Returns:
        Accuracy score between 0.0 and 1.0.
    """
    task_map = {t.task_id: t for t in tasks}
    scores: list[float] = []

    for trace in traces:
        task = task_map.get(trace.task_id)
        if task is None:
            continue

        expected_by_tool = {e.tool: e.params for e in task.expected_tool_calls}

        for tc in trace.tool_calls:
            exp_params = expected_by_tool.get(tc.tool_name)
            if exp_params is None:
                scores.append(0.0)
                continue
            scores.append(1.0 if _params_close(tc.params, exp_params) else 0.0)

    return float(np.mean(scores)) if scores else 0.0


def task_success_rate(traces: list[Trace]) -> float:
    """Compute task success rate (binary per task)."""
    if not traces:
        return 0.0
    return float(np.mean([1.0 if t.task_success else 0.0 for t in traces]))


def _params_close(actual: dict, expected: dict, tol: float = 1e-6) -> bool:
    """Check parameter match with numeric tolerance."""
    if set(actual.keys()) != set(expected.keys()):
        return False
    for k in expected:
        ev, av = expected[k], actual.get(k)
        if isinstance(ev, (int, float)) and isinstance(av, (int, float)):
            if abs(ev - av) > tol:
                return False
        elif str(ev) != str(av):
            return False
    return True
