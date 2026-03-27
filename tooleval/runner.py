"""Simulated agent runner for ToolEval.

The mock agent uses simple heuristic routing: for each task it inspects the
query keywords to decide which tool(s) to call. This is intentionally imperfect
so that the evaluation framework has realistic variation to measure.
"""

from __future__ import annotations

import random
from .schema import (
    Task, Trace, ToolCall, ToolConfig, PipelineStep,
)
from .tools import execute_tool

# Keyword-to-tool routing table (lowercase keywords)
_ROUTING_HINTS: dict[str, list[str]] = {
    "search": ["web_search"],
    "look up": ["web_search"],
    "find": ["web_search", "database_query"],
    "query": ["database_query"],
    "database": ["database_query"],
    "rows": ["database_query"],
    "calculate": ["calculator"],
    "compute": ["calculator"],
    "average": ["calculator", "code_interpreter"],
    "sum": ["calculator"],
    "math": ["calculator"],
    "code": ["code_interpreter"],
    "python": ["code_interpreter"],
    "script": ["code_interpreter"],
    "run": ["code_interpreter"],
    "file": ["file_reader"],
    "read": ["file_reader"],
    "document": ["file_reader"],
    "email": ["email_sender"],
    "send": ["email_sender"],
    "mail": ["email_sender"],
    "calendar": ["calendar_lookup"],
    "schedule": ["calendar_lookup"],
    "meeting": ["calendar_lookup"],
    "event": ["calendar_lookup"],
    "weather": ["weather_api"],
    "temperature": ["weather_api"],
    "forecast": ["weather_api"],
    "stock": ["market_data"],
    "market": ["market_data"],
    "price": ["market_data"],
    "trading": ["market_data"],
    "volume": ["market_data"],
    "translate": ["translator"],
    "translation": ["translator"],
    "language": ["translator"],
}


def _route_query(query: str, available_tools: list[str]) -> list[str]:
    """Determine which tools to invoke based on query keywords."""
    query_lower = query.lower()
    candidates: list[str] = []

    for keyword, tools in _ROUTING_HINTS.items():
        if keyword in query_lower:
            for t in tools:
                if t in available_tools and t not in candidates:
                    candidates.append(t)

    # Fallback: pick the first available tool
    if not candidates and available_tools:
        candidates.append(available_tools[0])

    return candidates


def run_agent(
    task: Task,
    available_tools: list[ToolConfig],
    step: PipelineStep,
    *,
    noise: float = 0.1,
    fail_rate: float = 0.05,
) -> Trace:
    """Simulate an agent executing a task.

    Args:
        task: The evaluation task to execute.
        available_tools: Tools available to the agent.
        step: Which pipeline step this execution belongs to.
        noise: Probability of making a routing mistake (0.0-1.0).
        fail_rate: Probability of a tool returning an error.

    Returns:
        Execution trace with all tool calls and final answer.
    """
    tool_names = [t.name for t in available_tools]
    routed = _route_query(task.query, tool_names)

    tool_calls: list[ToolCall] = []
    results: list[str] = []

    for i, tool_name in enumerate(routed, start=1):
        # Inject routing noise: occasionally pick a wrong tool
        if random.random() < noise and len(tool_names) > 1:
            tool_name = random.choice([t for t in tool_names if t != tool_name])

        # Build params from expected if available, else empty
        params = {}
        for exp in task.expected_tool_calls:
            if exp.tool == tool_name:
                params = dict(exp.params)
                break

        status, result = execute_tool(tool_name, params, fail_rate=fail_rate)

        retry_attempted = False
        if status == "error" and random.random() < 0.5:
            # 50% chance the agent retries on error
            retry_attempted = True
            status, result = execute_tool(tool_name, params, fail_rate=0.0)

        tool_calls.append(ToolCall(
            tool_name=tool_name,
            params=params,
            order=i,
            status=status,
            result=result,
            retry_attempted=retry_attempted,
        ))
        if status == "success":
            results.append(result)

    # Determine task success by checking if the right tools were used
    expected_tools = {e.tool for e in task.expected_tool_calls}
    actual_tools = {tc.tool_name for tc in tool_calls if tc.status == "success"}
    tool_correct = bool(expected_tools & actual_tools)

    # Simulate final answer quality (correlated with tool correctness)
    if tool_correct and random.random() > 0.15:
        final_answer = task.gold_answer
        task_success = True
    else:
        final_answer = results[0] if results else "I could not complete this task."
        task_success = final_answer == task.gold_answer

    primary_expected = task.expected_tool_calls[0].tool if task.expected_tool_calls else ""

    return Trace(
        task_id=task.task_id,
        step=step,
        tool_calls=tool_calls,
        final_answer=final_answer,
        task_success=task_success,
        expected_tool=primary_expected,
    )
