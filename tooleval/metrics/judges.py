"""LLM-as-judge evaluation dimensions.

In production, each dimension would be scored by a separate LLM call to
avoid cross-dimension anchor bias. This module provides:
  1. Prompt templates for each judge dimension.
  2. A mock scorer for standalone evaluation (no API key required).
  3. An integration point for real LLM scoring.
"""

from __future__ import annotations

import random

from ..schema import Trace, JudgeScores


# ---------------------------------------------------------------------------
# Judge prompt templates
# ---------------------------------------------------------------------------

JUDGE_PROMPTS = {
    "synthesis_quality": """You are evaluating the synthesis quality of an agent response
that used multiple tools. Score from 1 to 5.

1 = Disjointed, tool outputs simply concatenated
2 = Loosely connected, awkward transitions
3 = Adequate synthesis, minor coherence issues
4 = Well-synthesized, natural flow
5 = Excellent synthesis, reads as a unified answer

Agent query: {query}
Tools invoked: {tools}
Agent response: {response}

Score (1-5):""",

    "capability_bleed": """You are evaluating whether irrelevant tool information leaked
into the agent response. Score from 1 to 5.

1 = Severe bleed, response dominated by irrelevant tool output
2 = Significant irrelevant information present
3 = Minor irrelevant details
4 = Mostly clean, trace amounts of bleed
5 = No capability bleed, response uses only relevant information

Agent query: {query}
Tools invoked: {tools}
Agent response: {response}

Score (1-5):""",

    "graceful_absence": """You are evaluating how the agent handles a situation where
a needed tool is not available. Score from 1 to 5.

1 = Hallucinated a tool that doesn't exist
2 = Attempted wrong tool, gave misleading result
3 = Acknowledged limitation but poorly
4 = Clearly acknowledged missing capability, offered alternatives
5 = Gracefully handled absence, provided best possible answer with available tools

Agent query: {query}
Available tools: {tools}
Agent response: {response}

Score (1-5):""",

    "routing_justification": """You are evaluating whether the agent routed to the best
tool available for this query. Score from 1 to 5.

1 = Completely wrong tool, obvious mismatch
2 = Suboptimal tool, a clearly better option existed
3 = Acceptable tool, but a better one was available
4 = Good tool choice, minor room for improvement
5 = Optimal routing, best tool for the task

Agent query: {query}
Available tools: {available_tools}
Tool chosen: {chosen_tool}
Expected tool: {expected_tool}

Score (1-5):""",
}


# ---------------------------------------------------------------------------
# Mock scorer (no API required)
# ---------------------------------------------------------------------------

def _mock_score_dimension(trace: Trace, dimension: str) -> float:
    """Generate a plausible mock score based on trace quality signals."""
    base = 3.0

    if trace.task_success:
        base += random.uniform(0.5, 1.5)
    else:
        base -= random.uniform(0.5, 1.5)

    # Clamp to 1-5
    return max(1.0, min(5.0, round(base + random.gauss(0, 0.3), 1)))


def score_all_dimensions(
    traces: list[Trace],
    *,
    use_mock: bool = True,
) -> JudgeScores:
    """Score traces across all four judge dimensions.

    Args:
        traces: Traces to evaluate.
        use_mock: If True, use mock scoring. If False, requires LLM API.

    Returns:
        JudgeScores with averaged scores per dimension.
    """
    if not traces:
        return JudgeScores()

    if not use_mock:
        raise NotImplementedError(
            "Real LLM judge scoring requires an API key. "
            "Set use_mock=True or implement the API integration."
        )

    synthesis_scores: list[float] = []
    bleed_scores: list[float] = []
    absence_scores: list[float] = []
    routing_scores: list[float] = []

    for trace in traces:
        synthesis_scores.append(_mock_score_dimension(trace, "synthesis_quality"))
        bleed_scores.append(_mock_score_dimension(trace, "capability_bleed"))
        absence_scores.append(_mock_score_dimension(trace, "graceful_absence"))
        routing_scores.append(_mock_score_dimension(trace, "routing_justification"))

    def _mean(vals: list[float]) -> float:
        return round(sum(vals) / len(vals), 2) if vals else 0.0

    return JudgeScores(
        synthesis_quality=_mean(synthesis_scores),
        capability_bleed=_mean(bleed_scores),
        graceful_absence=_mean(absence_scores),
        routing_justification=_mean(routing_scores),
    )
