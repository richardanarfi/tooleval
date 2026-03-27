"""Command-line interface for ToolEval."""

from __future__ import annotations

import argparse
import sys

from .pipeline import EvalPipeline
from .report import print_report, save_report_json
from .tools import TOOL_REGISTRY, EXISTING_TOOLS, DEFAULT_NEW_TOOL
from .tasks import EXISTING_TASKS, NEW_TOOL_TASKS


def main(argv: list[str] | None = None) -> None:
    """Run the ToolEval evaluation pipeline from the command line."""
    parser = argparse.ArgumentParser(
        prog="tooleval",
        description="ToolEval: evaluate tool call quality in LLM agents.",
    )
    parser.add_argument(
        "--new-tool",
        default=DEFAULT_NEW_TOOL,
        choices=list(TOOL_REGISTRY.keys()),
        help=f"Tool under test (default: {DEFAULT_NEW_TOOL}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42).",
    )
    parser.add_argument(
        "--noise",
        type=float,
        default=0.1,
        help="Agent routing noise rate, 0.0-1.0 (default: 0.1).",
    )
    parser.add_argument(
        "--fail-rate",
        type=float,
        default=0.05,
        help="Tool failure rate for recovery simulation (default: 0.05).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to save JSON report (optional).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress the text report output.",
    )

    args = parser.parse_args(argv)

    # Build tool configs
    existing_tools = [TOOL_REGISTRY[name] for name in EXISTING_TOOLS]
    new_tool = TOOL_REGISTRY[args.new_tool]

    # Run pipeline
    pipeline = EvalPipeline(
        existing_tools=existing_tools,
        new_tool=new_tool,
        existing_tasks=EXISTING_TASKS,
        new_tool_tasks=NEW_TOOL_TASKS,
        seed=args.seed,
        noise=args.noise,
        fail_rate=args.fail_rate,
    )

    report = pipeline.run()

    # Output
    if not args.quiet:
        print_report(report)

    if args.output:
        save_report_json(report, args.output)
        print(f"\nJSON report saved to: {args.output}")


if __name__ == "__main__":
    main()
