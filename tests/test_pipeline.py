"""Tests for the 4-step evaluation pipeline."""

from tooleval.pipeline import EvalPipeline
from tooleval.schema import PipelineStep, EvalReport
from tooleval.tools import TOOL_REGISTRY, EXISTING_TOOLS, DEFAULT_NEW_TOOL
from tooleval.tasks import EXISTING_TASKS, NEW_TOOL_TASKS


def _build_pipeline(**kwargs) -> EvalPipeline:
    defaults = dict(
        existing_tools=[TOOL_REGISTRY[n] for n in EXISTING_TOOLS],
        new_tool=TOOL_REGISTRY[DEFAULT_NEW_TOOL],
        existing_tasks=EXISTING_TASKS,
        new_tool_tasks=NEW_TOOL_TASKS,
        seed=42,
        noise=0.1,
        fail_rate=0.05,
    )
    defaults.update(kwargs)
    return EvalPipeline(**defaults)


def test_pipeline_returns_report():
    pipeline = _build_pipeline()
    report = pipeline.run()
    assert isinstance(report, EvalReport)


def test_pipeline_four_steps():
    pipeline = _build_pipeline()
    report = pipeline.run()
    assert PipelineStep.EXISTING_BASELINE in report.traces
    assert PipelineStep.NEW_TOOL_BASELINE in report.traces
    assert PipelineStep.REVERSE_CHECK in report.traces
    assert PipelineStep.FORWARD_CHECK in report.traces


def test_pipeline_trace_counts():
    pipeline = _build_pipeline()
    report = pipeline.run()
    assert len(report.traces[PipelineStep.EXISTING_BASELINE]) == len(EXISTING_TASKS)
    assert len(report.traces[PipelineStep.NEW_TOOL_BASELINE]) == len(NEW_TOOL_TASKS)
    assert len(report.traces[PipelineStep.REVERSE_CHECK]) == len(EXISTING_TASKS)
    assert len(report.traces[PipelineStep.FORWARD_CHECK]) == len(NEW_TOOL_TASKS)


def test_pipeline_core_metrics_populated():
    pipeline = _build_pipeline()
    report = pipeline.run()
    assert len(report.core) > 0
    for tool_name, metrics in report.core.items():
        assert 0.0 <= metrics.tool_selection_accuracy <= 1.0
        assert 0.0 <= metrics.task_success_rate <= 1.0


def test_pipeline_regression_has_reverse_and_forward():
    pipeline = _build_pipeline()
    report = pipeline.run()
    # Reverse RRS should have entries for existing tools
    assert len(report.regression.reverse_rrs) > 0
    # Forward RRS should have entry for the new tool
    assert DEFAULT_NEW_TOOL in report.regression.forward_rrs


def test_pipeline_deterministic():
    report1 = _build_pipeline(seed=123).run()
    report2 = _build_pipeline(seed=123).run()
    # Same seed should give same core metrics
    for tool in report1.core:
        assert report1.core[tool].task_success_rate == report2.core[tool].task_success_rate


def test_pipeline_zero_noise():
    pipeline = _build_pipeline(noise=0.0, fail_rate=0.0)
    report = pipeline.run()
    # With no noise and no failures, success rate should be high
    for step_traces in report.traces.values():
        success_count = sum(1 for t in step_traces if t.task_success)
        assert success_count > 0


def test_pipeline_judge_scores():
    pipeline = _build_pipeline()
    report = pipeline.run()
    assert 1.0 <= report.judges.synthesis_quality <= 5.0
    assert 1.0 <= report.judges.capability_bleed <= 5.0
    assert 1.0 <= report.judges.graceful_absence <= 5.0
    assert 1.0 <= report.judges.routing_justification <= 5.0
