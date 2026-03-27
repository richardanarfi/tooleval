"""Tests for schema data models."""

from tooleval.schema import (
    Task, Trace, ToolCall, ToolConfig, ExpectedToolCall,
    TaskCategory, Difficulty, PipelineStep, FailureType, EvalReport,
)


def test_task_creation():
    task = Task(
        task_id="t1",
        category=TaskCategory.RETRIEVAL,
        difficulty=Difficulty.EASY,
        query="Test query",
        expected_tool_calls=[ExpectedToolCall(tool="web_search", params={"query": "test"})],
        gold_answer="Test answer",
    )
    assert task.task_id == "t1"
    assert task.category == TaskCategory.RETRIEVAL
    assert len(task.expected_tool_calls) == 1


def test_trace_defaults():
    trace = Trace(task_id="t1", step=PipelineStep.EXISTING_BASELINE)
    assert trace.tool_calls == []
    assert trace.final_answer == ""
    assert trace.task_success is False


def test_tool_call():
    tc = ToolCall(tool_name="calculator", params={"expression": "2+2"}, order=1)
    assert tc.status == "success"
    assert tc.retry_attempted is False


def test_pipeline_steps():
    assert len(PipelineStep) == 4
    assert PipelineStep.NEW_TOOL_BASELINE.value == "new_tool_baseline"


def test_failure_types():
    assert len(FailureType) == 6
    assert FailureType.TOOL_HALLUCINATION.value == "tool_hallucination"


def test_eval_report_defaults():
    report = EvalReport()
    assert report.core == {}
    assert report.regression.reverse_rrs == {}
    assert report.failures.counts == {}
