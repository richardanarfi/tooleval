"""Pass-to-fail flip count metrics."""

from __future__ import annotations

from ..schema import Trace


def reverse_flip_count(
    baseline_traces: list[Trace],
    reverse_traces: list[Trace],
) -> dict[str, int]:
    """Count tasks that passed at Existing Baseline but fail at Reverse Check.

    Returns:
        Dict mapping tool_name -> flip count.
    """
    return _compute_flips(baseline_traces, reverse_traces)


def forward_flip_count(
    new_baseline_traces: list[Trace],
    forward_traces: list[Trace],
) -> dict[str, int]:
    """Count tasks that passed at New Tool Baseline but fail at Forward Check.

    Returns:
        Dict mapping tool_name -> flip count.
    """
    return _compute_flips(new_baseline_traces, forward_traces)


def _compute_flips(
    before_traces: list[Trace],
    after_traces: list[Trace],
) -> dict[str, int]:
    """Count pass-to-fail flips between two sets of traces."""
    before_map = {t.task_id: t for t in before_traces}
    after_map = {t.task_id: t for t in after_traces}

    flips: dict[str, int] = {}

    for task_id, before in before_map.items():
        after = after_map.get(task_id)
        if after is None:
            continue

        if before.task_success and not after.task_success:
            tool = before.expected_tool or "unknown"
            flips[tool] = flips.get(tool, 0) + 1

    return flips
