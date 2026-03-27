"""Report generation for ToolEval evaluation results."""

from __future__ import annotations

import json
from pathlib import Path

from .schema import EvalReport, PipelineStep, FailureType


def print_report(report: EvalReport) -> str:
    """Generate a formatted text report from evaluation results.

    Returns the report as a string (also prints it).
    """
    lines: list[str] = []

    def _section(title: str) -> None:
        lines.append("")
        lines.append("=" * 70)
        lines.append(f"  {title}")
        lines.append("=" * 70)

    def _subsection(title: str) -> None:
        lines.append("")
        lines.append(f"  --- {title} ---")

    # Header
    lines.append("=" * 70)
    lines.append("  TOOLEVAL EVALUATION REPORT")
    lines.append("=" * 70)

    # Trace summary
    _section("PIPELINE EXECUTION SUMMARY")
    for step in PipelineStep:
        traces = report.traces.get(step, [])
        success = sum(1 for t in traces if t.task_success)
        lines.append(f"  {step.value:25s}  {len(traces):3d} tasks  |  {success:3d} passed  |  {len(traces) - success:3d} failed")

    # Core metrics per tool
    _section("CORE METRICS (per tool, from baseline)")
    lines.append(f"  {'Tool':<22s} {'TSA':>8s} {'Param Acc':>10s} {'Success':>10s}")
    lines.append("  " + "-" * 52)
    for tool_name, metrics in sorted(report.core.items()):
        lines.append(
            f"  {tool_name:<22s} {metrics.tool_selection_accuracy:>7.1%}"
            f" {metrics.parameter_accuracy:>10.1%}"
            f" {metrics.task_success_rate:>10.1%}"
        )

    # Regression metrics
    _section("REGRESSION ANALYSIS")
    _subsection("Reverse RRS (Step 1 vs Step 3: did new tool hurt existing tools?)")
    lines.append(f"  {'Tool':<22s} {'RRS':>8s} {'p-value':>10s} {'Sig?':>6s}")
    lines.append("  " + "-" * 48)
    for tool_name, rrs in sorted(report.regression.reverse_rrs.items()):
        p = report.regression.reverse_p_values.get(tool_name, 1.0)
        sig = "YES" if p < 0.05 else "no"
        lines.append(f"  {tool_name:<22s} {rrs:>+7.1%} {p:>10.4f} {sig:>6s}")

    _subsection("Forward RRS (Step 2 vs Step 4: did existing tools hurt new tool?)")
    for tool_name, frs in sorted(report.regression.forward_rrs.items()):
        p = report.regression.forward_p_values.get(tool_name, 1.0)
        sig = "YES" if p < 0.05 else "no"
        lines.append(f"  {tool_name:<22s} {frs:>+7.1%} {p:>10.4f} {sig:>6s}")

    _subsection("Pass-to-Fail Flips")
    if report.regression.reverse_flip_count:
        lines.append("  Reverse (existing tools regressed):")
        for tool, count in sorted(report.regression.reverse_flip_count.items()):
            lines.append(f"    {tool}: {count} flips")
    if report.regression.forward_flip_count:
        lines.append("  Forward (new tool regressed):")
        for tool, count in sorted(report.regression.forward_flip_count.items()):
            lines.append(f"    {tool}: {count} flips")

    # Interaction metrics
    _section("INTERACTION METRICS")
    _subsection("Tool Dominance Index (positive = starvation)")
    for tool, tdi in sorted(report.interaction.tool_dominance_index.items()):
        indicator = " [!]" if tdi > 0.1 else ""
        lines.append(f"  {tool:<22s} {tdi:>+.4f}{indicator}")

    _subsection("Routing Entropy")
    lines.append(f"  Baseline:  {report.interaction.routing_entropy_baseline:.4f}")
    lines.append(f"  Combined:  {report.interaction.routing_entropy_combined:.4f}")
    lines.append(f"  Delta:     {report.interaction.routing_entropy_delta:+.4f}")

    if report.interaction.shapley_interaction:
        _subsection("Shapley Interaction Index")
        for pair, sii in sorted(report.interaction.shapley_interaction.items()):
            lines.append(f"  {pair[0]} x {pair[1]}: {sii:+.4f}")

    # LLM-as-Judge scores
    _section("LLM-AS-JUDGE SCORES (1-5 scale)")
    lines.append(f"  Synthesis Quality:      {report.judges.synthesis_quality:.2f}")
    lines.append(f"  Capability Bleed:       {report.judges.capability_bleed:.2f}")
    lines.append(f"  Graceful Absence:       {report.judges.graceful_absence:.2f}")
    lines.append(f"  Routing Justification:  {report.judges.routing_justification:.2f}")

    # Failure taxonomy
    _section("FAILURE TAXONOMY")
    if report.failures.counts:
        for ft, count in sorted(report.failures.counts.items(), key=lambda x: -x[1]):
            lines.append(f"  {ft.value:<25s} {count:>4d} occurrences")
    else:
        lines.append("  No failures recorded.")

    lines.append("")
    lines.append("=" * 70)
    lines.append("  END OF REPORT")
    lines.append("=" * 70)

    text = "\n".join(lines)
    print(text)
    return text


def save_report_json(report: EvalReport, path: str | Path) -> None:
    """Save report data as JSON for programmatic consumption."""
    data = {
        "pipeline_summary": {},
        "core_metrics": {},
        "regression": {
            "reverse_rrs": report.regression.reverse_rrs,
            "forward_rrs": report.regression.forward_rrs,
            "reverse_flip_count": report.regression.reverse_flip_count,
            "forward_flip_count": report.regression.forward_flip_count,
        },
        "interaction": {
            "tool_dominance_index": report.interaction.tool_dominance_index,
            "routing_entropy_baseline": report.interaction.routing_entropy_baseline,
            "routing_entropy_combined": report.interaction.routing_entropy_combined,
            "routing_entropy_delta": report.interaction.routing_entropy_delta,
        },
        "judges": {
            "synthesis_quality": report.judges.synthesis_quality,
            "capability_bleed": report.judges.capability_bleed,
            "graceful_absence": report.judges.graceful_absence,
            "routing_justification": report.judges.routing_justification,
        },
        "failures": {ft.value: count for ft, count in report.failures.counts.items()},
    }

    # Pipeline summary
    for step in PipelineStep:
        traces = report.traces.get(step, [])
        data["pipeline_summary"][step.value] = {
            "total": len(traces),
            "passed": sum(1 for t in traces if t.task_success),
            "failed": sum(1 for t in traces if not t.task_success),
        }

    # Core metrics
    for tool_name, metrics in report.core.items():
        data["core_metrics"][tool_name] = {
            "tool_selection_accuracy": metrics.tool_selection_accuracy,
            "parameter_accuracy": metrics.parameter_accuracy,
            "task_success_rate": metrics.task_success_rate,
        }

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2))
