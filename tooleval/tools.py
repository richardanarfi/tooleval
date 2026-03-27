"""Mock tool executors for standalone evaluation."""

from __future__ import annotations

import random
from .schema import ToolConfig


# ---------------------------------------------------------------------------
# Tool registry
# ---------------------------------------------------------------------------

TOOL_REGISTRY: dict[str, ToolConfig] = {
    "web_search": ToolConfig(
        name="web_search",
        description="Search the web for current information. Returns relevant snippets.",
        parameters={"query": "str"},
    ),
    "database_query": ToolConfig(
        name="database_query",
        description="Query a structured database. Supports SQL-like filters.",
        parameters={"table": "str", "filter": "str"},
    ),
    "calculator": ToolConfig(
        name="calculator",
        description="Perform arithmetic and mathematical operations.",
        parameters={"expression": "str"},
    ),
    "code_interpreter": ToolConfig(
        name="code_interpreter",
        description="Execute Python code and return the output.",
        parameters={"code": "str"},
    ),
    "file_reader": ToolConfig(
        name="file_reader",
        description="Read contents of a file given its path.",
        parameters={"path": "str"},
    ),
    "email_sender": ToolConfig(
        name="email_sender",
        description="Send an email to a specified recipient.",
        parameters={"to": "str", "subject": "str", "body": "str"},
    ),
    "calendar_lookup": ToolConfig(
        name="calendar_lookup",
        description="Look up calendar events for a date range.",
        parameters={"start_date": "str", "end_date": "str"},
    ),
    "weather_api": ToolConfig(
        name="weather_api",
        description="Get current weather or forecast for a location.",
        parameters={"location": "str", "forecast_days": "int"},
    ),
    "market_data": ToolConfig(
        name="market_data",
        description="Retrieve financial market data for a given symbol.",
        parameters={"symbol": "str", "range": "str", "metric": "str"},
    ),
    "translator": ToolConfig(
        name="translator",
        description="Translate text between languages.",
        parameters={"text": "str", "source_lang": "str", "target_lang": "str"},
    ),
}

# Baseline tools (the "existing" set)
EXISTING_TOOLS = [
    "web_search", "database_query", "calculator",
    "code_interpreter", "file_reader", "email_sender",
]

# Default new tool to test
DEFAULT_NEW_TOOL = "calendar_lookup"


# ---------------------------------------------------------------------------
# Mock executor
# ---------------------------------------------------------------------------

# Canned responses keyed by (tool_name, simplified_query_hint)
_CANNED: dict[str, list[str]] = {
    "web_search": [
        "Alexander Fleming discovered penicillin in 1928.",
        "The speed of light is approximately 299,792,458 m/s.",
        "Python 3.12 was released in October 2023.",
    ],
    "database_query": [
        "3 rows returned: [{id: 1, value: 42}, {id: 2, value: 17}, {id: 3, value: 89}]",
        "Query returned 0 rows.",
        "1 row returned: [{name: 'Acme Corp', revenue: 1200000}]",
    ],
    "calculator": [
        "Result: 42",
        "Result: 3.14159",
        "Result: 1024",
    ],
    "code_interpreter": [
        "Output: [2, 3, 5, 7, 11, 13]",
        "Output: {'mean': 45.2, 'std': 12.8}",
        "Output: 'Hello, World!'",
    ],
    "file_reader": [
        "File contents: 'quarterly_report.csv' — 150 rows, 8 columns.",
        "File contents: 'config.yaml' — 23 lines.",
    ],
    "email_sender": [
        "Email sent successfully.",
    ],
    "calendar_lookup": [
        "2 events found: [Team standup 9:00 AM, Design review 2:00 PM]",
        "No events found for the specified range.",
    ],
    "weather_api": [
        "San Francisco: 62°F, partly cloudy, wind 12 mph W.",
        "New York: 45°F, overcast, wind 8 mph NE.",
    ],
    "market_data": [
        "AAPL 5-day avg volume: 58.2M, 30-day avg: 62.1M",
        "MSFT closing price: $378.91, change: +1.2%",
    ],
    "translator": [
        "Translation: 'Bonjour le monde'",
        "Translation: 'Hola mundo'",
    ],
}


def execute_tool(tool_name: str, params: dict, *, fail_rate: float = 0.0) -> tuple[str, str]:
    """Execute a mock tool and return (status, result).

    Args:
        tool_name: Name of the tool to execute.
        params: Parameters passed to the tool.
        fail_rate: Probability of simulating a tool error (0.0-1.0).

    Returns:
        Tuple of (status, result) where status is "success" or "error".
    """
    if tool_name not in TOOL_REGISTRY:
        return ("error", f"Tool '{tool_name}' does not exist.")

    if random.random() < fail_rate:
        return ("error", f"Tool '{tool_name}' encountered a transient error.")

    responses = _CANNED.get(tool_name, ["Mock result."])
    return ("success", random.choice(responses))
