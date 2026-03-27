"""Four-step evaluation pipeline for ToolEval.

Steps:
  1. Existing Baseline  — existing tools × existing tasks
  2. New Tool Baseline   — new tool only × new tool tasks
  3. Reverse Check       — all tools × existing tasks
  4. Forward Check       — all tools × new tool tasks
"""

from __future__ import annotations

import random

from .schema import (
    EvalReport,
    PipelineStep,
    ToolConfig,
    Task,
    Trace,
    CoreMetrics,
    RegressionMetrics,
    InteractionMetrics,
    FailureReport,
    FailureType,
)
from .runner import run_agent
from .failures import classify_trace
from .metrics.core import tool_selection_accuracy, parameter_accuracy, task_success_rate
from .metrics.interaction import (
    tool_regression_score,
    forward_regression_score,
    tool_dominance_index,
    routing_entropy,
)
from .metrics.flips import reverse_flip_count, forward_flip_count
from .metrics.judges import score_all_dimensions


class EvalPipeline:
    """Four-step evaluation pipeline.

    Args:
        existing_tools: Tool configs for the existing toolkit.
        new_tool: Tool config for the tool under test.
        existing_tasks: Benchmark tasks targeting existing tools.
        new_tool_tasks: Benchmark tasks targeting the new tool.
        seed: Random seed for reproducibility.
        noise: Agent routing noise rate.
        fail_rate: Tool failure rate for recovery tasks.
    """

    def __init__(
        self,
        existing_tools: list[ToolConfig],
        new_tool: ToolConfig,
        existing_tasks: list[Task],
        new_tool_tasks: list[Task],
        *,
        seed: int = 42,
        noise: float = 0.1,
        fail_rate: float = 0.05,
    ):
        self.existing_tools = existing_tools
        self.new_tool = new_tool
        self.existing_tasks = existing_tasks
        self.new_tool_tasks = new_tool_tasks
        self.seed = seed
        self.noise = noise
        self.fail_rate = fail_rate

    def run(self) -> EvalReport:
        """Execute the full 4-step pipeline and return an EvalReport."""
        random.seed(self.seed)
        all_tools = self.existing_tools + [self.new_tool]

        # Step 1: Existing Baseline
        step1_traces = self._execute_step(
            self.existing_tools, self.existing_tasks, PipelineStep.EXISTING_BASELINE,
        )

        # Step 2: New Tool Baseline
        step2_traces = self._execute_step(
            [self.new_tool], self.new_tool_tasks, PipelineStep.NEW_TOOL_BASELINE,
        )

        # Step 3: Reverse Check
        step3_traces = self._execute_step(
            all_tools, self.existing_tasks, PipelineStep.REVERSE_CHECK,
        )

        # Step 4: Forward Check
        step4_traces = self._execute_step(
            all_tools, self.new_tool_tasks, PipelineStep.FORWARD_CHECK,
        )

        # Compute all metrics
        report = self._compute_report(step1_traces, step2_traces, step3_traces, step4_traces)

        # Store traces
        report.traces = {
            PipelineStep.EXISTING_BASELINE: step1_traces,
            PipelineStep.NEW_TOOL_BASELINE: step2_traces,
            PipelineStep.REVERSE_CHECK: step3_traces,
            PipelineStep.FORWARD_CHECK: step4_traces,
        }

        return report

    def _execute_step(
        self,
        tools: list[ToolConfig],
        tasks: list[Task],
        step: PipelineStep,
    ) -> list[Trace]:
        """Run all tasks through the agent with the given tool configuration."""
        traces: list[Trace] = []
        for task in tasks:
            trace = run_agent(
                task, tools, step,
                noise=self.noise,
                fail_rate=self.fail_rate,
            )
            traces.append(trace)
        return traces

    def _compute_report(
        self,
        step1: list[Trace],
        step2: list[Trace],
        step3: list[Trace],
        step4: list[Trace],
    ) -> EvalReport:
        """Compute all metrics from the four pipeline steps."""
        all_tasks = self.existing_tasks + self.new_tool_tasks
        all_tool_names = {t.name for t in self.existing_tools} | {self.new_tool.name}

        # --- Core metrics (per tool, from baseline) ---
        core: dict[str, CoreMetrics] = {}
        for tool_name in all_tool_names:
            # Use the appropriate baseline traces
            if tool_name == self.new_tool.name:
                base_traces = step2
                base_tasks = self.new_tool_tasks
            else:
                base_traces = step1
                base_tasks = self.existing_tasks

            core[tool_name] = CoreMetrics(
                tool_selection_accuracy=tool_selection_accuracy(base_traces, base_tasks, tool_name),
                parameter_accuracy=parameter_accuracy(base_traces, base_tasks),
                task_success_rate=task_success_rate(base_traces),
            )

        # --- Regression metrics ---
        regression = RegressionMetrics()

        # Reverse: Step 1 vs Step 3 (existing tools)
        for tool_name in [t.name for t in self.existing_tools]:
            trs = tool_regression_score(step1, step3, tool_name)
            regression.reverse_rrs[tool_name] = trs["value"]
            regression.reverse_p_values[tool_name] = trs["p_value"]

        regression.reverse_flip_count = reverse_flip_count(step1, step3)

        # Forward: Step 2 vs Step 4 (new tool)
        frs = forward_regression_score(step2, step4, self.new_tool.name)
        regression.forward_rrs[self.new_tool.name] = frs["value"]
        regression.forward_p_values[self.new_tool.name] = frs["p_value"]
        regression.forward_flip_count = forward_flip_count(step2, step4)

        # --- Interaction metrics ---
        interaction = InteractionMetrics()
        interaction.tool_dominance_index = tool_dominance_index(step1, step3)
        interaction.routing_entropy_baseline = routing_entropy(step1)
        interaction.routing_entropy_combined = routing_entropy(step3)
        interaction.routing_entropy_delta = (
            interaction.routing_entropy_combined - interaction.routing_entropy_baseline
        )

        # --- Failure analysis ---
        available = all_tool_names
        failure_counts: dict[FailureType, int] = {}
        failure_details: list[dict] = []

        for traces in [step1, step2, step3, step4]:
            for trace in traces:
                failures = classify_trace(trace, available)
                for f in failures:
                    ft = f["failure_type"]
                    failure_counts[ft] = failure_counts.get(ft, 0) + 1
                    failure_details.append(f)

        failures = FailureReport(counts=failure_counts, details=failure_details)

        # --- LLM-as-judge (mock) ---
        all_traces = step1 + step2 + step3 + step4
        judges = score_all_dimensions(all_traces, use_mock=True)

        return EvalReport(
            core=core,
            regression=regression,
            interaction=interaction,
            judges=judges,
            failures=failures,
        )
