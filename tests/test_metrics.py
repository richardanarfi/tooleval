"""Tests for metrics modules."""

import math

from tooleval.schema import Trace, Task, ToolCall, ExpectedToolCall, TaskCategory, Difficulty, PipelineStep
from tooleval.metrics.core import tool_selection_accuracy, parameter_accuracy, task_success_rate
from tooleval.metrics.interaction import (
    tool_regression_score,
    forward_regression_score,
    routing_entropy,
    shapley_interaction_index,
)
from tooleval.metrics.flips import reverse_flip_count, forward_flip_count


def _make_task(task_id: str, tool: str) -> Task:
    return Task(
        task_id=task_id,
        category=TaskCategory.RETRIEVAL,
        difficulty=Difficulty.EASY,
        query="test",
        expected_tool_calls=[ExpectedToolCall(tool=tool, params={"q": "test"})],
        gold_answer="answer",
        owner_tool=tool,
    )


def _make_trace(task_id: str, tool_used: str, success: bool, step: PipelineStep = PipelineStep.EXISTING_BASELINE) -> Trace:
    return Trace(
        task_id=task_id,
        step=step,
        tool_calls=[ToolCall(tool_name=tool_used, params={"q": "test"})],
        final_answer="answer" if success else "wrong",
        task_success=success,
        expected_tool=tool_used,
    )


# --- Core metrics ---

def test_tsa_perfect():
    tasks = [_make_task("t1", "web_search"), _make_task("t2", "web_search")]
    traces = [
        _make_trace("t1", "web_search", True),
        _make_trace("t2", "web_search", True),
    ]
    assert tool_selection_accuracy(traces, tasks) == 1.0


def test_tsa_half():
    tasks = [_make_task("t1", "web_search"), _make_task("t2", "calculator")]
    traces = [
        _make_trace("t1", "web_search", True),
        _make_trace("t2", "web_search", False),  # wrong tool
    ]
    # t2 expects calculator but got web_search → 0. t1 → 1. avg = 0.5
    assert tool_selection_accuracy(traces, tasks) == 0.5


def test_task_success_rate():
    traces = [
        _make_trace("t1", "web_search", True),
        _make_trace("t2", "web_search", False),
        _make_trace("t3", "web_search", True),
    ]
    assert abs(task_success_rate(traces) - 2 / 3) < 1e-6


def test_task_success_rate_empty():
    assert task_success_rate([]) == 0.0


# --- Regression metrics ---

def test_trs_no_regression():
    baseline = [_make_trace(f"t{i}", "web_search", True) for i in range(5)]
    perturbed = [_make_trace(f"t{i}", "web_search", True) for i in range(5)]
    result = tool_regression_score(baseline, perturbed, "web_search")
    assert result["value"] == 0.0


def test_trs_full_regression():
    baseline = [_make_trace(f"t{i}", "web_search", True) for i in range(5)]
    # In perturbed, the tool is no longer called (agent uses a different tool)
    perturbed = [_make_trace(f"t{i}", "calculator", False) for i in range(5)]
    # But these traces have expected_tool="calculator", not "web_search"
    # Need traces with expected_tool="web_search" that fail
    for t in perturbed:
        t.expected_tool = "web_search"
    result = tool_regression_score(baseline, perturbed, "web_search")
    assert result["value"] == -1.0  # complete regression


# --- Flip counts ---

def test_reverse_flips():
    baseline = [
        _make_trace("t1", "web_search", True),
        _make_trace("t2", "web_search", True),
        _make_trace("t3", "web_search", False),
    ]
    reverse = [
        _make_trace("t1", "web_search", False),  # flip!
        _make_trace("t2", "web_search", True),
        _make_trace("t3", "web_search", False),
    ]
    flips = reverse_flip_count(baseline, reverse)
    assert flips.get("web_search", 0) == 1


def test_forward_flips_empty():
    flips = forward_flip_count([], [])
    assert flips == {}


# --- Routing entropy ---

def test_entropy_single_tool():
    traces = [_make_trace(f"t{i}", "web_search", True) for i in range(10)]
    e = routing_entropy(traces)
    assert e == 0.0  # all same tool → zero entropy


def test_entropy_two_tools_uniform():
    traces = [_make_trace(f"t{i}", "web_search", True) for i in range(5)]
    traces += [_make_trace(f"t{i+5}", "calculator", True) for i in range(5)]
    e = routing_entropy(traces)
    assert abs(e - 1.0) < 0.01  # 2 tools, uniform → entropy = 1.0


# --- Shapley ---

def test_shapley_no_interaction():
    # Additive: Q(a+b) = Q(a) + Q(b) - Q(baseline) → SII = 0
    sii = shapley_interaction_index(
        quality_both=0.8,
        quality_tool_a=0.5,
        quality_tool_b=0.5,
        quality_baseline=0.2,
    )
    assert abs(sii) < 1e-6


def test_shapley_destructive():
    sii = shapley_interaction_index(
        quality_both=0.3,
        quality_tool_a=0.5,
        quality_tool_b=0.5,
        quality_baseline=0.2,
    )
    assert sii < 0  # destructive interaction
