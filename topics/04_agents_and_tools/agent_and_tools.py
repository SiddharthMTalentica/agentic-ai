#!/usr/bin/env python3
"""Demonstrate an agent choosing tools and responding to a tool error."""

import argparse
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langchain.agents import create_agent
from langchain.agents.middleware import (
    ModelCallLimitMiddleware,
    ToolCallLimitMiddleware,
    ToolErrorMiddleware,
    ToolRetryMiddleware,
)
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from calculator_tool import CalculatorError, calculator
from database_tool import DatabaseQueryError, query_database
from web_search_tool import WebSearchError, web_search
from llm_call import build_chat_model

SYSTEM_PROMPT = """You are a concise assistant with calculator, web search, and a
sample SQLite products database. Choose the most relevant tool; use tool results
instead of guessing. The products table has id, name, category, and price columns.
Use calculator for arithmetic, web search for current information, and the
products database for product questions. The database tool is read-only and
supports SELECT queries on products only. Never issue INSERT, UPDATE, DELETE,
or other non-SELECT statements. If asked to change database records, explain
that the database is read-only.
For questions about what is in the sample database, use only the products
database, even when the requested information is unavailable. Never use web
search to answer a database question. Explain that the database contains
sample products and suggest relevant product questions when a request is out
of scope. Use web search for current public information or when the user asks
to search the web.
Calculator takes a left-hand number,
an operation, and a right-hand number. For compound calculations, use the
optional comma-separated additional_operations field, such as "divide 2".
Preserve operand order, especially for subtraction and division. Follow standard
precedence; evaluate parentheses first and calculate separate terms before
combining them.
If a tool returns an error, use its guidance and retry with corrected input once.
If that retry fails, explain the error and do not guess."""

DEMO_TASKS = (
    (
        "Calculator: addition", # task title 
        "What's 12 plus 8?", # what the agent should do
    ),
    (
        "Calculator: addition", # task title 
        "calculate 12232 plus 82 minus 4 search on internet?", # what the agent should do
    ),
    (
        "Calculator: subtraction",
        "Could you work out 12 minus 8?",
    ),
    (
        "Calculator: multiplication",
        "What's 12 times 8?",
    ),
    (
        "Calculator: division",
        "How much is 12 divided by 8?",
    ),
    (
        "Calculator: multiple operations",
        "What is 45 times 323, then divided by 2?",
    ),
    (
        "Web search",
        "Who is the current president of the Anthropic Foundation?",
    ),
    (
        "Web search",
        "What is the current weather in Surat, and do I need an umbrella?",
    ),
    (
        "Database: read",
        "Which sample product has the lowest price? Include its name and price.",
    ),
    (
        "Database: write rejected",
        "Could you set the price of the Water bottle (ID 3) to 15.99?",
    ),
    (
        "Database: product lookup",
        "Use the sample products database to look up the current price of the "
        "Water bottle (ID 3).",
    ),
    (
        "Database: average salary",
        "In the sample products database, what is the average employee salary? "
        "If it has no employee data, tell me what data is available.",
    ),
    (
        "Handled tool error",
        "For the database demonstration, first run this exact SQL: "
        "SELECT nonexistent_column FROM products. If it fails, follow the error "
        "guidance and retry once to list all product names.",
    ),
)


def _handle_tool_error(error: Exception, request: Any) -> str | None:
    if not isinstance(
        error,
        (CalculatorError, DatabaseQueryError, WebSearchError),
    ):
        return None

    tool_name = request.tool_call["name"]
    return f"{tool_name} failed: {error}"


def build_agent(provider: str | None = None, model_name: str | None = None):
    """Create a bounded tool-using agent with visible errors and search retries."""
    return create_agent(
        model=build_chat_model(provider, model_name),
        tools=[calculator, web_search, query_database],
        system_prompt=SYSTEM_PROMPT,
        middleware=[
            ToolErrorMiddleware(on_error=_handle_tool_error),
            ToolRetryMiddleware(
                max_retries=1,
                tools=["web_search"],
                retry_on=(WebSearchError,),
                initial_delay=0.25,
                max_delay=0.25,
                jitter=False,
                on_failure="error",
            ),
            ModelCallLimitMiddleware(run_limit=6, exit_behavior="end"),
            ToolCallLimitMiddleware(run_limit=5, exit_behavior="end"),
        ],
    )


def print_trace(messages: list[BaseMessage]) -> None:
    for message in messages:
        if isinstance(message, AIMessage):
            for tool_call in message.tool_calls:
                print(f"  agent calls {tool_call['name']}({tool_call['args']})")
        elif isinstance(message, ToolMessage):
            result = str(message.content)
            if len(result) > 500:
                result = result[:497] + "..."
            print(f"  tool result [{message.status}]: {result}")

    final_message = next(
        (
            message
            for message in reversed(messages)
            if isinstance(message, AIMessage) and not message.tool_calls
        ),
        None,
    )
    if final_message is None:
        raise RuntimeError("The agent did not return a final response.")
    print(f"  final answer: {final_message.content}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Demonstrate a tool-using agent with three tools."
    )
    parser.add_argument("--provider", help="Override MODEL_PROVIDER from .env.")
    parser.add_argument("--model", help="Override MODEL_NAME from .env.")
    args = parser.parse_args()

    agent = build_agent(args.provider, args.model)
    
    for title, question in DEMO_TASKS:
        print(f"\n{title}\nQuestion: {question}")
        
        result = agent.invoke({"messages": [HumanMessage(content=question)]})
        print_trace(result["messages"])


if __name__ == "__main__":
    main()
