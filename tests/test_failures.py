"""Tests for the failure taxonomy classifier."""

from tooleval.schema import ToolCall, ExpectedToolCall, FailureType
from tooleval.failures import classify_failure, _params_match


AVAILABLE = {"web_search", "calculator", "database_query", "code_interpreter"}


def test_tool_hallucination():
    tc = ToolCall(tool_name="nonexistent_tool", params={}, order=1)
    exp = ExpectedToolCall(tool="web_search", params={"query": "test"}, order=1)
    assert classify_failure(tc, exp, AVAILABLE) == FailureType.TOOL_HALLUCINATION


def test_wrong_tool():
    tc = ToolCall(tool_name="calculator", params={}, order=1)
    exp = ExpectedToolCall(tool="web_search", params={"query": "test"}, order=1)
    assert classify_failure(tc, exp, AVAILABLE) == FailureType.WRONG_TOOL


def test_param_fabrication():
    tc = ToolCall(tool_name="web_search", params={"query": "wrong"}, order=1)
    exp = ExpectedToolCall(tool="web_search", params={"query": "test"}, order=1)
    assert classify_failure(tc, exp, AVAILABLE) == FailureType.PARAM_FABRICATION


def test_composition_error():
    tc = ToolCall(tool_name="web_search", params={"query": "test"}, order=2)
    exp = ExpectedToolCall(tool="web_search", params={"query": "test"}, order=1)
    assert classify_failure(tc, exp, AVAILABLE) == FailureType.COMPOSITION_ERROR


def test_recovery_failure():
    tc = ToolCall(tool_name="web_search", params={"query": "test"}, order=1, status="error", retry_attempted=False)
    exp = ExpectedToolCall(tool="web_search", params={"query": "test"}, order=1)
    assert classify_failure(tc, exp, AVAILABLE) == FailureType.RECOVERY_FAILURE


def test_params_match_exact():
    assert _params_match({"a": "hello"}, {"a": "hello"})
    assert not _params_match({"a": "hello"}, {"a": "world"})


def test_params_match_numeric_tolerance():
    assert _params_match({"x": 3.14}, {"x": 3.14})
    assert not _params_match({"x": 3.14}, {"x": 9.99})


def test_params_match_missing_key():
    assert not _params_match({"a": 1}, {"a": 1, "b": 2})
