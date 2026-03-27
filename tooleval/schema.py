"""Core data models for ToolEval."""

from __future__ import annotations

import enum
from dataclasses import dataclass, field


class TaskCategory(str, enum.Enum):
    RETRIEVAL = "retrieval"
    CALCULATION = "calculation"
    MULTI_STEP = "multi_step"
    RECOVERY = "recovery"


class Difficulty(str, enum.Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class FailureType(str, enum.Enum):
    TOOL_HALLUCINATION = "tool_hallucination"
    WRONG_TOOL = "wrong_tool"
    PARAM_FABRICATION = "param_fabrication"
    COMPOSITION_ERROR = "composition_error"
    RECOVERY_FAILURE = "recovery_failure"
    PREMATURE_TERMINATION = "premature_termination"


class PipelineStep(str, enum.Enum):
    EXISTING_BASELINE = "existing_baseline"
    NEW_TOOL_BASELINE = "new_tool_baseline"
    REVERSE_CHECK = "reverse_check"
    FORWARD_CHECK = "forward_check"


@dataclass
class ExpectedToolCall:
    """A single expected tool invocation within a task."""
    tool: str
    params: dict = field(default_factory=dict)
    order: int = 1


@dataclass
class Task:
    """A benchmark evaluation task."""
    task_id: str
    category: TaskCategory
    difficulty: Difficulty
    query: str
    expected_tool_calls: list[ExpectedToolCall]
    gold_answer: str
    acceptable_alternatives: list[str] = field(default_factory=list)
    owner_tool: str | None = None  # which tool "owns" this task (for baseline assignment)


@dataclass
class ToolCall:
    """A single tool invocation recorded during execution."""
    tool_name: str
    params: dict = field(default_factory=dict)
    order: int = 1
    status: str = "success"  # "success" | "error"
    result: str = ""
    retry_attempted: bool = False


@dataclass
class Trace:
    """Full execution trace for one task."""
    task_id: str
    step: PipelineStep
    tool_calls: list[ToolCall] = field(default_factory=list)
    final_answer: str = ""
    task_success: bool = False
    expected_tool: str = ""  # primary expected tool name


@dataclass
class ToolConfig:
    """Definition of a tool available to the agent."""
    name: str
    description: str
    parameters: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Metric result containers
# ---------------------------------------------------------------------------

@dataclass
class CoreMetrics:
    """Per-tool core metric results."""
    tool_selection_accuracy: float = 0.0
    parameter_accuracy: float = 0.0
    task_success_rate: float = 0.0


@dataclass
class RegressionMetrics:
    """Regression scores comparing two pipeline steps."""
    reverse_rrs: dict[str, float] = field(default_factory=dict)   # tool_name -> score
    forward_rrs: dict[str, float] = field(default_factory=dict)
    reverse_flip_count: dict[str, int] = field(default_factory=dict)
    forward_flip_count: dict[str, int] = field(default_factory=dict)
    reverse_p_values: dict[str, float] = field(default_factory=dict)
    forward_p_values: dict[str, float] = field(default_factory=dict)


@dataclass
class InteractionMetrics:
    """Interaction-level metrics."""
    tool_dominance_index: dict[str, float] = field(default_factory=dict)
    routing_entropy_baseline: float = 0.0
    routing_entropy_combined: float = 0.0
    routing_entropy_delta: float = 0.0
    shapley_interaction: dict[tuple[str, str], float] = field(default_factory=dict)


@dataclass
class JudgeScores:
    """LLM-as-judge scores (1-5 scale per dimension)."""
    synthesis_quality: float = 0.0
    capability_bleed: float = 0.0
    graceful_absence: float = 0.0
    routing_justification: float = 0.0


@dataclass
class FailureReport:
    """Aggregated failure classification results."""
    counts: dict[FailureType, int] = field(default_factory=dict)
    details: list[dict] = field(default_factory=list)  # per-task failure info


@dataclass
class EvalReport:
    """Complete evaluation report from the 4-step pipeline."""
    core: dict[str, CoreMetrics] = field(default_factory=dict)  # tool_name -> metrics
    regression: RegressionMetrics = field(default_factory=RegressionMetrics)
    interaction: InteractionMetrics = field(default_factory=InteractionMetrics)
    judges: JudgeScores = field(default_factory=JudgeScores)
    failures: FailureReport = field(default_factory=FailureReport)
    traces: dict[PipelineStep, list[Trace]] = field(default_factory=dict)
