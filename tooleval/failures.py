"""Failure taxonomy classifier for tool call errors."""

from __future__ import annotations

from .schema import ToolCall, ExpectedToolCall, FailureType, Trace


def classify_failure(
    trace_call: ToolCall,
    expected: ExpectedToolCall,
    available_tools: set[str],
) -> FailureType:
    """Classify a single failed tool call into the failure taxonomy.

    Args:
        trace_call: The actual tool call from the agent.
        expected: The expected tool call for this step.
        available_tools: Set of tool names available to the agent.

    Returns:
        The classified failure type.
    """
    if trace_call.tool_name not in available_tools:
        return FailureType.TOOL_HALLUCINATION

    if trace_call.tool_name != expected.tool:
        return FailureType.WRONG_TOOL

    if not _params_match(trace_call.params, expected.params):
        return FailureType.PARAM_FABRICATION

    if trace_call.order != expected.order:
        return FailureType.COMPOSITION_ERROR

    if trace_call.status == "error" and not trace_call.retry_attempted:
        return FailureType.RECOVERY_FAILURE

    return FailureType.PREMATURE_TERMINATION


def classify_trace(trace: Trace, available_tools: set[str]) -> list[dict]:
    """Classify all failures in a trace.

    Returns a list of dicts with task_id, call index, failure_type, and details.
    """
    from .schema import FailureType  # noqa: F811 (re-import for clarity)

    failures: list[dict] = []

    # Build expected call lookup by order
    # We need the task's expected calls — stored externally, passed via trace info
    # For now, we work with what's available in the trace
    for i, tc in enumerate(trace.tool_calls):
        if tc.status == "error" and not tc.retry_attempted:
            failures.append({
                "task_id": trace.task_id,
                "call_index": i,
                "failure_type": FailureType.RECOVERY_FAILURE,
                "tool": tc.tool_name,
                "details": f"Tool returned error, no retry attempted.",
            })
        elif tc.tool_name not in available_tools:
            failures.append({
                "task_id": trace.task_id,
                "call_index": i,
                "failure_type": FailureType.TOOL_HALLUCINATION,
                "tool": tc.tool_name,
                "details": f"Tool '{tc.tool_name}' not in available set.",
            })

    return failures


def _params_match(actual: dict, expected: dict) -> bool:
    """Check if actual parameters match expected parameters.

    Uses exact match for string params and tolerance for numeric params.
    """
    if set(actual.keys()) != set(expected.keys()):
        return False

    for key in expected:
        exp_val = expected[key]
        act_val = actual.get(key)

        if act_val is None:
            return False

        # Numeric tolerance
        if isinstance(exp_val, (int, float)) and isinstance(act_val, (int, float)):
            if abs(exp_val - act_val) > 1e-6:
                return False
        elif str(act_val) != str(exp_val):
            return False

    return True
