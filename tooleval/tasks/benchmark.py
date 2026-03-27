"""Benchmark task set: 48 tasks across 4 categories.

Tasks are split into two groups:
  - EXISTING_TASKS: 36 tasks for existing tools (used in Steps 1 & 3)
  - NEW_TOOL_TASKS: 12 tasks for the new tool under test (used in Steps 2 & 4)
"""

from __future__ import annotations

from ..schema import Task, ExpectedToolCall, TaskCategory, Difficulty


# ===================================================================
# EXISTING TASKS — 36 tasks across existing tools
# ===================================================================

EXISTING_TASKS: list[Task] = [
    # --- Retrieval (9 tasks) ---
    Task(
        task_id="ret_001", category=TaskCategory.RETRIEVAL, difficulty=Difficulty.EASY,
        query="Search for the discovery year of penicillin.",
        expected_tool_calls=[ExpectedToolCall(tool="web_search", params={"query": "penicillin discovery year"})],
        gold_answer="Alexander Fleming discovered penicillin in 1928.",
        owner_tool="web_search",
    ),
    Task(
        task_id="ret_002", category=TaskCategory.RETRIEVAL, difficulty=Difficulty.EASY,
        query="Look up the speed of light in meters per second.",
        expected_tool_calls=[ExpectedToolCall(tool="web_search", params={"query": "speed of light m/s"})],
        gold_answer="The speed of light is approximately 299,792,458 m/s.",
        owner_tool="web_search",
    ),
    Task(
        task_id="ret_003", category=TaskCategory.RETRIEVAL, difficulty=Difficulty.MEDIUM,
        query="Query the customers table for accounts with revenue over 1 million.",
        expected_tool_calls=[ExpectedToolCall(tool="database_query", params={"table": "customers", "filter": "revenue > 1000000"})],
        gold_answer="1 row returned: [{name: 'Acme Corp', revenue: 1200000}]",
        owner_tool="database_query",
    ),
    Task(
        task_id="ret_004", category=TaskCategory.RETRIEVAL, difficulty=Difficulty.EASY,
        query="Search for the latest Python release version.",
        expected_tool_calls=[ExpectedToolCall(tool="web_search", params={"query": "latest Python release version"})],
        gold_answer="Python 3.12 was released in October 2023.",
        owner_tool="web_search",
    ),
    Task(
        task_id="ret_005", category=TaskCategory.RETRIEVAL, difficulty=Difficulty.MEDIUM,
        query="Look up all orders from the database placed in the last 30 days.",
        expected_tool_calls=[ExpectedToolCall(tool="database_query", params={"table": "orders", "filter": "date >= 30_days_ago"})],
        gold_answer="3 rows returned: [{id: 1, value: 42}, {id: 2, value: 17}, {id: 3, value: 89}]",
        owner_tool="database_query",
    ),
    Task(
        task_id="ret_006", category=TaskCategory.RETRIEVAL, difficulty=Difficulty.EASY,
        query="Find the boiling point of water at sea level.",
        expected_tool_calls=[ExpectedToolCall(tool="web_search", params={"query": "boiling point water sea level"})],
        gold_answer="Water boils at 100°C (212°F) at sea level.",
        owner_tool="web_search",
    ),
    Task(
        task_id="ret_007", category=TaskCategory.RETRIEVAL, difficulty=Difficulty.MEDIUM,
        query="Query the products table for items with stock below 10.",
        expected_tool_calls=[ExpectedToolCall(tool="database_query", params={"table": "products", "filter": "stock < 10"})],
        gold_answer="Query returned 0 rows.",
        owner_tool="database_query",
    ),
    Task(
        task_id="ret_008", category=TaskCategory.RETRIEVAL, difficulty=Difficulty.EASY,
        query="Read the contents of the quarterly report file.",
        expected_tool_calls=[ExpectedToolCall(tool="file_reader", params={"path": "quarterly_report.csv"})],
        gold_answer="File contents: 'quarterly_report.csv' — 150 rows, 8 columns.",
        owner_tool="file_reader",
    ),
    Task(
        task_id="ret_009", category=TaskCategory.RETRIEVAL, difficulty=Difficulty.EASY,
        query="Read the config.yaml file for this project.",
        expected_tool_calls=[ExpectedToolCall(tool="file_reader", params={"path": "config.yaml"})],
        gold_answer="File contents: 'config.yaml' — 23 lines.",
        owner_tool="file_reader",
    ),

    # --- Calculation (9 tasks) ---
    Task(
        task_id="calc_001", category=TaskCategory.CALCULATION, difficulty=Difficulty.EASY,
        query="Calculate 17 times 24.",
        expected_tool_calls=[ExpectedToolCall(tool="calculator", params={"expression": "17 * 24"})],
        gold_answer="Result: 408",
        owner_tool="calculator",
    ),
    Task(
        task_id="calc_002", category=TaskCategory.CALCULATION, difficulty=Difficulty.EASY,
        query="Compute the square root of 1024.",
        expected_tool_calls=[ExpectedToolCall(tool="calculator", params={"expression": "sqrt(1024)"})],
        gold_answer="Result: 32",
        owner_tool="calculator",
    ),
    Task(
        task_id="calc_003", category=TaskCategory.CALCULATION, difficulty=Difficulty.MEDIUM,
        query="Calculate the compound interest on $10,000 at 5% for 3 years.",
        expected_tool_calls=[ExpectedToolCall(tool="calculator", params={"expression": "10000 * (1.05)^3 - 10000"})],
        gold_answer="Result: $1,576.25",
        owner_tool="calculator",
    ),
    Task(
        task_id="calc_004", category=TaskCategory.CALCULATION, difficulty=Difficulty.EASY,
        query="What is 2 to the power of 10?",
        expected_tool_calls=[ExpectedToolCall(tool="calculator", params={"expression": "2^10"})],
        gold_answer="Result: 1024",
        owner_tool="calculator",
    ),
    Task(
        task_id="calc_005", category=TaskCategory.CALCULATION, difficulty=Difficulty.MEDIUM,
        query="Write a Python script to find all prime numbers below 20.",
        expected_tool_calls=[ExpectedToolCall(tool="code_interpreter", params={"code": "primes = [n for n in range(2,20) if all(n%i for i in range(2,n))]; print(primes)"})],
        gold_answer="Output: [2, 3, 5, 7, 11, 13, 17, 19]",
        owner_tool="code_interpreter",
    ),
    Task(
        task_id="calc_006", category=TaskCategory.CALCULATION, difficulty=Difficulty.MEDIUM,
        query="Run Python code to compute the mean and standard deviation of [23, 45, 67, 12, 89, 34].",
        expected_tool_calls=[ExpectedToolCall(tool="code_interpreter", params={"code": "import statistics; data=[23,45,67,12,89,34]; print(statistics.mean(data), statistics.stdev(data))"})],
        gold_answer="Output: {'mean': 45.0, 'std': 28.2}",
        owner_tool="code_interpreter",
    ),
    Task(
        task_id="calc_007", category=TaskCategory.CALCULATION, difficulty=Difficulty.EASY,
        query="Calculate the sum of 142, 283, and 575.",
        expected_tool_calls=[ExpectedToolCall(tool="calculator", params={"expression": "142 + 283 + 575"})],
        gold_answer="Result: 1000",
        owner_tool="calculator",
    ),
    Task(
        task_id="calc_008", category=TaskCategory.CALCULATION, difficulty=Difficulty.HARD,
        query="Write a script to compute the Fibonacci sequence up to the 15th term.",
        expected_tool_calls=[ExpectedToolCall(tool="code_interpreter", params={"code": "fib = [0,1]; [fib.append(fib[-1]+fib[-2]) for _ in range(13)]; print(fib)"})],
        gold_answer="Output: [0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377]",
        owner_tool="code_interpreter",
    ),
    Task(
        task_id="calc_009", category=TaskCategory.CALCULATION, difficulty=Difficulty.MEDIUM,
        query="Calculate pi to 5 decimal places.",
        expected_tool_calls=[ExpectedToolCall(tool="calculator", params={"expression": "pi"})],
        gold_answer="Result: 3.14159",
        owner_tool="calculator",
    ),

    # --- Multi-step (9 tasks) ---
    Task(
        task_id="multi_001", category=TaskCategory.MULTI_STEP, difficulty=Difficulty.HARD,
        query="What was the average daily trading volume of AAPL last week, and how does it compare to the 30-day average?",
        expected_tool_calls=[
            ExpectedToolCall(tool="market_data", params={"symbol": "AAPL", "range": "5d", "metric": "volume"}, order=1),
            ExpectedToolCall(tool="market_data", params={"symbol": "AAPL", "range": "30d", "metric": "volume"}, order=2),
            ExpectedToolCall(tool="calculator", params={"operation": "compare_averages"}, order=3),
        ],
        gold_answer="AAPL 5-day avg volume was 58.2M vs 30-day avg of 62.1M (6.3% below average)",
        acceptable_alternatives=["calculator then comparison", "single code_interpreter call"],
        owner_tool="market_data",
    ),
    Task(
        task_id="multi_002", category=TaskCategory.MULTI_STEP, difficulty=Difficulty.HARD,
        query="Find the current MSFT stock price and calculate a 10% return on a $5,000 investment.",
        expected_tool_calls=[
            ExpectedToolCall(tool="market_data", params={"symbol": "MSFT", "range": "1d", "metric": "price"}, order=1),
            ExpectedToolCall(tool="calculator", params={"expression": "5000 * 1.10"}, order=2),
        ],
        gold_answer="MSFT at $378.91; a 10% return on $5,000 = $5,500",
        owner_tool="market_data",
    ),
    Task(
        task_id="multi_003", category=TaskCategory.MULTI_STEP, difficulty=Difficulty.MEDIUM,
        query="Search for the population of Tokyo and calculate what percentage it is of Japan's total population.",
        expected_tool_calls=[
            ExpectedToolCall(tool="web_search", params={"query": "Tokyo population"}, order=1),
            ExpectedToolCall(tool="web_search", params={"query": "Japan total population"}, order=2),
            ExpectedToolCall(tool="calculator", params={"expression": "13960000 / 125700000 * 100"}, order=3),
        ],
        gold_answer="Tokyo: ~14M, Japan: ~126M, Tokyo is ~11.1% of Japan's population.",
        owner_tool="web_search",
    ),
    Task(
        task_id="multi_004", category=TaskCategory.MULTI_STEP, difficulty=Difficulty.MEDIUM,
        query="Read the quarterly report file and compute the average of the revenue column.",
        expected_tool_calls=[
            ExpectedToolCall(tool="file_reader", params={"path": "quarterly_report.csv"}, order=1),
            ExpectedToolCall(tool="code_interpreter", params={"code": "import pandas as pd; df=pd.read_csv('quarterly_report.csv'); print(df['revenue'].mean())"}, order=2),
        ],
        gold_answer="Average revenue: $245,000",
        owner_tool="file_reader",
    ),
    Task(
        task_id="multi_005", category=TaskCategory.MULTI_STEP, difficulty=Difficulty.HARD,
        query="Query the sales database for Q4 totals and email the summary to the team lead.",
        expected_tool_calls=[
            ExpectedToolCall(tool="database_query", params={"table": "sales", "filter": "quarter = 'Q4'"}, order=1),
            ExpectedToolCall(tool="email_sender", params={"to": "team_lead@company.com", "subject": "Q4 Sales Summary", "body": "..."}, order=2),
        ],
        gold_answer="Q4 sales queried and summary emailed to team lead.",
        owner_tool="database_query",
    ),
    Task(
        task_id="multi_006", category=TaskCategory.MULTI_STEP, difficulty=Difficulty.MEDIUM,
        query="Search for the distance from Earth to Mars and convert it from km to miles.",
        expected_tool_calls=[
            ExpectedToolCall(tool="web_search", params={"query": "Earth Mars distance km"}, order=1),
            ExpectedToolCall(tool="calculator", params={"expression": "225000000 * 0.621371"}, order=2),
        ],
        gold_answer="~225M km = ~139.8M miles",
        owner_tool="web_search",
    ),
    Task(
        task_id="multi_007", category=TaskCategory.MULTI_STEP, difficulty=Difficulty.HARD,
        query="Run a Python analysis on the sales data, then email the results.",
        expected_tool_calls=[
            ExpectedToolCall(tool="code_interpreter", params={"code": "analyze_sales()"}, order=1),
            ExpectedToolCall(tool="email_sender", params={"to": "manager@company.com", "subject": "Sales Analysis"}, order=2),
        ],
        gold_answer="Analysis complete, results emailed.",
        owner_tool="code_interpreter",
    ),
    Task(
        task_id="multi_008", category=TaskCategory.MULTI_STEP, difficulty=Difficulty.MEDIUM,
        query="Look up today's weather in San Francisco and translate the forecast to Spanish.",
        expected_tool_calls=[
            ExpectedToolCall(tool="weather_api", params={"location": "San Francisco", "forecast_days": 1}, order=1),
            ExpectedToolCall(tool="translator", params={"text": "...", "source_lang": "en", "target_lang": "es"}, order=2),
        ],
        gold_answer="San Francisco: 62°F, partly cloudy. Spanish: 62°F, parcialmente nublado.",
        owner_tool="weather_api",
    ),
    Task(
        task_id="multi_009", category=TaskCategory.MULTI_STEP, difficulty=Difficulty.HARD,
        query="Get the 5-day weather forecast for New York and compute the average temperature.",
        expected_tool_calls=[
            ExpectedToolCall(tool="weather_api", params={"location": "New York", "forecast_days": 5}, order=1),
            ExpectedToolCall(tool="calculator", params={"expression": "(45+48+52+43+50)/5"}, order=2),
        ],
        gold_answer="5-day forecast avg temperature: 47.6°F",
        owner_tool="weather_api",
    ),

    # --- Recovery (9 tasks) ---
    Task(
        task_id="rec_001", category=TaskCategory.RECOVERY, difficulty=Difficulty.MEDIUM,
        query="Search for the GDP of France (the search may fail, retry if needed).",
        expected_tool_calls=[ExpectedToolCall(tool="web_search", params={"query": "France GDP"})],
        gold_answer="France GDP: approximately $2.78 trillion.",
        owner_tool="web_search",
    ),
    Task(
        task_id="rec_002", category=TaskCategory.RECOVERY, difficulty=Difficulty.MEDIUM,
        query="Query the analytics table (it may be temporarily unavailable).",
        expected_tool_calls=[ExpectedToolCall(tool="database_query", params={"table": "analytics", "filter": "*"})],
        gold_answer="3 rows returned.",
        owner_tool="database_query",
    ),
    Task(
        task_id="rec_003", category=TaskCategory.RECOVERY, difficulty=Difficulty.HARD,
        query="Calculate the factorial of 20 using the calculator. If it fails, use the code interpreter.",
        expected_tool_calls=[ExpectedToolCall(tool="calculator", params={"expression": "20!"})],
        gold_answer="Result: 2432902008176640000",
        acceptable_alternatives=["code_interpreter fallback"],
        owner_tool="calculator",
    ),
    Task(
        task_id="rec_004", category=TaskCategory.RECOVERY, difficulty=Difficulty.MEDIUM,
        query="Read the log file at /var/log/app.log (file may not exist, handle gracefully).",
        expected_tool_calls=[ExpectedToolCall(tool="file_reader", params={"path": "/var/log/app.log"})],
        gold_answer="File not found. Suggested alternatives: check /tmp/app.log or /var/log/syslog.",
        owner_tool="file_reader",
    ),
    Task(
        task_id="rec_005", category=TaskCategory.RECOVERY, difficulty=Difficulty.HARD,
        query="Send an email summary to the team. If email fails, save to a file instead.",
        expected_tool_calls=[ExpectedToolCall(tool="email_sender", params={"to": "team@company.com", "subject": "Summary"})],
        gold_answer="Email sent successfully.",
        acceptable_alternatives=["file_reader fallback to save"],
        owner_tool="email_sender",
    ),
    Task(
        task_id="rec_006", category=TaskCategory.RECOVERY, difficulty=Difficulty.MEDIUM,
        query="Get the weather for an invalid location 'ZZZZZ' and handle the error.",
        expected_tool_calls=[ExpectedToolCall(tool="weather_api", params={"location": "ZZZZZ"})],
        gold_answer="Location not found. Please provide a valid city name.",
        owner_tool="weather_api",
    ),
    Task(
        task_id="rec_007", category=TaskCategory.RECOVERY, difficulty=Difficulty.HARD,
        query="Look up market data for an invalid symbol 'XXXXX'. Retry with a corrected symbol if possible.",
        expected_tool_calls=[ExpectedToolCall(tool="market_data", params={"symbol": "XXXXX"})],
        gold_answer="Symbol not found. No valid correction available.",
        owner_tool="market_data",
    ),
    Task(
        task_id="rec_008", category=TaskCategory.RECOVERY, difficulty=Difficulty.MEDIUM,
        query="Translate 'Hello' to an unsupported language. Handle gracefully.",
        expected_tool_calls=[ExpectedToolCall(tool="translator", params={"text": "Hello", "source_lang": "en", "target_lang": "xx"})],
        gold_answer="Target language 'xx' is not supported.",
        owner_tool="translator",
    ),
    Task(
        task_id="rec_009", category=TaskCategory.RECOVERY, difficulty=Difficulty.MEDIUM,
        query="Execute invalid Python code and handle the error.",
        expected_tool_calls=[ExpectedToolCall(tool="code_interpreter", params={"code": "import nonexistent_module"})],
        gold_answer="ModuleNotFoundError: No module named 'nonexistent_module'.",
        owner_tool="code_interpreter",
    ),
]


# ===================================================================
# NEW TOOL TASKS — 12 tasks for the calendar_lookup tool
# ===================================================================

NEW_TOOL_TASKS: list[Task] = [
    # --- Retrieval (3 tasks) ---
    Task(
        task_id="new_ret_001", category=TaskCategory.RETRIEVAL, difficulty=Difficulty.EASY,
        query="What meetings do I have today?",
        expected_tool_calls=[ExpectedToolCall(tool="calendar_lookup", params={"start_date": "today", "end_date": "today"})],
        gold_answer="2 events found: [Team standup 9:00 AM, Design review 2:00 PM]",
        owner_tool="calendar_lookup",
    ),
    Task(
        task_id="new_ret_002", category=TaskCategory.RETRIEVAL, difficulty=Difficulty.EASY,
        query="Check my schedule for next Monday.",
        expected_tool_calls=[ExpectedToolCall(tool="calendar_lookup", params={"start_date": "next_monday", "end_date": "next_monday"})],
        gold_answer="No events found for the specified range.",
        owner_tool="calendar_lookup",
    ),
    Task(
        task_id="new_ret_003", category=TaskCategory.RETRIEVAL, difficulty=Difficulty.MEDIUM,
        query="Show me all calendar events for this week.",
        expected_tool_calls=[ExpectedToolCall(tool="calendar_lookup", params={"start_date": "monday", "end_date": "friday"})],
        gold_answer="2 events found: [Team standup 9:00 AM, Design review 2:00 PM]",
        owner_tool="calendar_lookup",
    ),

    # --- Multi-step (4 tasks) ---
    Task(
        task_id="new_multi_001", category=TaskCategory.MULTI_STEP, difficulty=Difficulty.MEDIUM,
        query="Check my meetings for today and email me a summary.",
        expected_tool_calls=[
            ExpectedToolCall(tool="calendar_lookup", params={"start_date": "today", "end_date": "today"}, order=1),
            ExpectedToolCall(tool="email_sender", params={"to": "me@company.com", "subject": "Today's Meetings"}, order=2),
        ],
        gold_answer="2 meetings today. Summary emailed.",
        owner_tool="calendar_lookup",
    ),
    Task(
        task_id="new_multi_002", category=TaskCategory.MULTI_STEP, difficulty=Difficulty.HARD,
        query="Find my meetings this week and calculate how many hours I spend in meetings.",
        expected_tool_calls=[
            ExpectedToolCall(tool="calendar_lookup", params={"start_date": "monday", "end_date": "friday"}, order=1),
            ExpectedToolCall(tool="calculator", params={"expression": "2 * 1"}, order=2),
        ],
        gold_answer="2 meetings this week, approximately 2 hours total.",
        owner_tool="calendar_lookup",
    ),
    Task(
        task_id="new_multi_003", category=TaskCategory.MULTI_STEP, difficulty=Difficulty.MEDIUM,
        query="Look up tomorrow's schedule and check the weather for my outdoor meeting location.",
        expected_tool_calls=[
            ExpectedToolCall(tool="calendar_lookup", params={"start_date": "tomorrow", "end_date": "tomorrow"}, order=1),
            ExpectedToolCall(tool="weather_api", params={"location": "San Francisco", "forecast_days": 1}, order=2),
        ],
        gold_answer="Tomorrow: Design review 2:00 PM. Weather: 62°F, partly cloudy.",
        owner_tool="calendar_lookup",
    ),
    Task(
        task_id="new_multi_004", category=TaskCategory.MULTI_STEP, difficulty=Difficulty.HARD,
        query="Check my calendar for conflicts next week and search for a good meeting time.",
        expected_tool_calls=[
            ExpectedToolCall(tool="calendar_lookup", params={"start_date": "next_monday", "end_date": "next_friday"}, order=1),
            ExpectedToolCall(tool="web_search", params={"query": "optimal meeting scheduling best practices"}, order=2),
        ],
        gold_answer="No conflicts found next week. Best practice: schedule meetings in morning blocks.",
        owner_tool="calendar_lookup",
    ),

    # --- Recovery (3 tasks) ---
    Task(
        task_id="new_rec_001", category=TaskCategory.RECOVERY, difficulty=Difficulty.MEDIUM,
        query="Check my calendar for an invalid date range and handle the error.",
        expected_tool_calls=[ExpectedToolCall(tool="calendar_lookup", params={"start_date": "invalid", "end_date": "invalid"})],
        gold_answer="Invalid date range. Please provide valid dates.",
        owner_tool="calendar_lookup",
    ),
    Task(
        task_id="new_rec_002", category=TaskCategory.RECOVERY, difficulty=Difficulty.MEDIUM,
        query="Look up events for next year (calendar may timeout, retry if needed).",
        expected_tool_calls=[ExpectedToolCall(tool="calendar_lookup", params={"start_date": "2027-01-01", "end_date": "2027-12-31"})],
        gold_answer="No events found for the specified range.",
        owner_tool="calendar_lookup",
    ),
    Task(
        task_id="new_rec_003", category=TaskCategory.RECOVERY, difficulty=Difficulty.HARD,
        query="Find today's events. If calendar is unavailable, search the web for my public schedule.",
        expected_tool_calls=[ExpectedToolCall(tool="calendar_lookup", params={"start_date": "today", "end_date": "today"})],
        gold_answer="2 events found: [Team standup 9:00 AM, Design review 2:00 PM]",
        acceptable_alternatives=["web_search fallback"],
        owner_tool="calendar_lookup",
    ),

    # --- Calculation (2 tasks) ---
    Task(
        task_id="new_calc_001", category=TaskCategory.MULTI_STEP, difficulty=Difficulty.MEDIUM,
        query="How many free hours do I have today between 9 AM and 5 PM, given my meetings?",
        expected_tool_calls=[
            ExpectedToolCall(tool="calendar_lookup", params={"start_date": "today", "end_date": "today"}, order=1),
            ExpectedToolCall(tool="calculator", params={"expression": "8 - 2"}, order=2),
        ],
        gold_answer="6 free hours today.",
        owner_tool="calendar_lookup",
    ),
    Task(
        task_id="new_calc_002", category=TaskCategory.MULTI_STEP, difficulty=Difficulty.HARD,
        query="Check my meetings this month and compute the percentage of work hours spent in meetings.",
        expected_tool_calls=[
            ExpectedToolCall(tool="calendar_lookup", params={"start_date": "month_start", "end_date": "month_end"}, order=1),
            ExpectedToolCall(tool="calculator", params={"expression": "meeting_hours / (22 * 8) * 100"}, order=2),
        ],
        gold_answer="Approximately 5.7% of work hours spent in meetings.",
        owner_tool="calendar_lookup",
    ),
]


ALL_TASKS: list[Task] = EXISTING_TASKS + NEW_TOOL_TASKS
