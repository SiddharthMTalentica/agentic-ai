#!/usr/bin/env python3
"""Compare a single LLM prompt, a fixed workflow, and a tool-using agent.

Run from the project root:
    python topics/02_agent_fundamentals/agent_fundamentals.py
    python topics/02_agent_fundamentals/agent_fundamentals.py --mode agent

The examples use the provider/model in .env and clearly labeled sample order data.
"""

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import (
    ModelCallLimitMiddleware,
    ToolCallLimitMiddleware,
)
from langchain.chat_models import init_chat_model
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import tool

load_dotenv(PROJECT_ROOT / ".env")

from llm_call import call_llm

DEMO_QUERY = "Where is order A-104, and can I return it?"
DEMO_ORDER_ID = "A-104"

# In-memory fixtures keep the exercise deterministic and require no real order system.
SAMPLE_ORDERS = {
    DEMO_ORDER_ID: {
        "order_id": DEMO_ORDER_ID,
        "item": "Wireless headphones",
        "category": "electronics",
        "status": "In transit",
        "estimated_delivery": "2026-12-20",
        "delivered": False,
    }
}
SAMPLE_POLICIES = {
    "electronics": (
        "Eligible for return within 30 days after delivery. "
        "Start a return from the order page; the item must include its accessories."
    )
}

AGENT_SYSTEM_PROMPT = """You are a customer-support assistant using sample store data.
Before answering, identify every kind of information requested:
- For order status or delivery, you MUST call lookup_order.
- For returns, refunds, or return eligibility, you MUST call get_return_policy.
If the request needs both, call both tools before answering. Use the tool results
rather than guessing. After observing all required results, answer briefly and do
not claim a return has started. A returned order record means the order was
found; never say it could not be located. If delivered is false, explain that
the return window starts after delivery and do not say the order is currently
eligible or that a return can be started now. Order status does not contain the
return policy; do not answer a return-policy question until get_return_policy
has returned its result."""


@tool
def lookup_order(order_id: str) -> str:
    """Look up a sample order by its ID and return its status and item details."""
    order = SAMPLE_ORDERS.get(order_id.upper())
    if order is None:
        return json.dumps({"error": "Order not found in sample data."})
    return json.dumps(order)


@tool
def get_return_policy(category: str) -> str:
    """Get the sample store's return policy for a product category.

    Must be called for every question about returns, refunds, or eligibility.
    Do not guess the policy from order status or general knowledge.
    """
    policy = SAMPLE_POLICIES.get(category.lower())
    if policy is None:
        return json.dumps({"error": "No policy found in sample data."})
    return json.dumps({"category": category.lower(), "policy": policy})


def build_llm(
    provider: Optional[str] = None,
    model_name: Optional[str] = None,
):
    """Create the configured chat model for the tool-calling agent."""
    provider = provider or os.getenv("MODEL_PROVIDER")
    model_name = model_name or os.getenv("MODEL_NAME")
    if not provider or not model_name:
        raise ValueError("Set MODEL_PROVIDER and MODEL_NAME in the project .env file.")

    model_options: dict[str, object] = {
        "temperature": float(os.getenv("MODEL_TEMPERATURE", "0.2"))
    }
    if provider == "ollama":
        model_options["base_url"] = os.getenv(
            "OLLAMA_BASE_URL",
            "http://localhost:11434",
        )
    return init_chat_model(
        model_name,
        model_provider=provider,
        **model_options,
    )


def run_prompt(query: str, provider: Optional[str], model_name: Optional[str]) -> str:
    """Answer in one model call using context supplied directly in the prompt."""
    order = SAMPLE_ORDERS[DEMO_ORDER_ID]
    policy = SAMPLE_POLICIES[order["category"]]
    answer = call_llm(
        [
            SystemMessage(
                content=(
                    "Answer the customer using only the supplied sample order "
                    "and policy. The order record below is authoritative and was "
                    "successfully found. Do not say it could not be located, claim "
                    "to change order status, or say a return has been started. If "
                    "delivered is false, say the return window starts after delivery; "
                    "do not say the order is eligible yet or that a return can be "
                    "started now."
                )
            ),
            HumanMessage(
                content=(
                    f"Customer: {query}\n\n"
                    f"Sample order context: {json.dumps(order)}\n"
                    f"Sample return policy: {policy}"
                )
            ),
        ],
        provider=provider,
        model_name=model_name,
    )
    return answer


def run_workflow(
    query: str,
    provider: Optional[str],
    model_name: Optional[str],
) -> tuple[str, list[tuple[str, str]]]:
    """Run fixed retrieval steps, then ask the LLM to draft a grounded answer."""
    order_result = lookup_order.invoke({"order_id": DEMO_ORDER_ID})
    order = json.loads(order_result)
    if "error" in order:
        return f"Workflow stopped: {order['error']}", [
            ("lookup_order", order_result)
        ]

    policy_result = get_return_policy.invoke({"category": order["category"]})
    policy = json.loads(policy_result)
    if "error" in policy:
        return f"Workflow stopped: {policy['error']}", [
            ("lookup_order", order_result),
            ("get_return_policy", policy_result),
        ]

    answer = call_llm(
        [
            SystemMessage(
                content=(
                    "Draft a concise customer-support response using only the "
                    "retrieved data. The order record below was successfully found. "
                    "Do not say it could not be located, claim to change the order, "
                    "or say a return has been started. The return window starts "
                    "after delivery; if delivered is false, do not say the order is "
                    "eligible yet or that a return can be started now."
                )
            ),
            HumanMessage(
                content=(
                    f"Customer: {query}\n"
                    f"Order data: {json.dumps(order)}\n"
                    f"Return policy: {policy['policy']}"
                )
            ),
        ],
        provider=provider,
        model_name=model_name,
    )
    return answer, [
        ("lookup_order", order_result),
        ("get_return_policy", policy_result),
    ]


def build_tool_agent(
    provider: Optional[str] = None,
    model_name: Optional[str] = None,
):
    """Create an agent that chooses which sample data tools to call."""
    tools = [lookup_order, get_return_policy]
    return create_agent(
        model=build_llm(provider, model_name),
        tools=tools,
        system_prompt=AGENT_SYSTEM_PROMPT,
        middleware=[
            ModelCallLimitMiddleware(run_limit=6, exit_behavior="end"),
            ToolCallLimitMiddleware(run_limit=5, exit_behavior="end"),
        ],
    )


def print_workflow_trace(steps: list[tuple[str, str]]) -> None:
    print("Fixed steps: lookup_order -> get_return_policy -> LLM drafts response")
    for tool_name, result in steps:
        print(f"  tool {tool_name}: {result}")


def print_agent_trace(query: str, messages: Sequence[BaseMessage]) -> None:
    print(f"  user: {query}")
    for message in messages:
        if isinstance(message, AIMessage):
            for tool_call in message.tool_calls:
                print(f"  agent calls {tool_call['name']}({tool_call['args']})")
        elif isinstance(message, ToolMessage):
            print(f"  tool result: {message.content}")

    final_message = next(
        (
            message
            for message in reversed(messages)
            if isinstance(message, AIMessage) and not message.tool_calls
        ),
        None,
    )
    if final_message is None or not isinstance(final_message.content, str):
        raise RuntimeError("The agent did not return a text response.")
    print(f"  final answer: {final_message.content}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare a prompt, fixed workflow, and tool-using agent."
    )
    parser.add_argument(
        "--mode",
        choices=("all", "prompt", "workflow", "agent"),
        default="all",
        help="Which LLM example to run (default: all three).",
    )
    parser.add_argument(
        "--query",
        default=DEMO_QUERY,
        help="Customer question; the sample data contains order A-104.",
    )
    parser.add_argument("--provider", help="Override MODEL_PROVIDER from .env.")
    parser.add_argument("--model", help="Override MODEL_NAME from .env.")
    args = parser.parse_args()

    modes = ("prompt", "workflow", "agent") if args.mode == "all" else (args.mode,)
    print("Customer-support comparison using sample order A-104 (not live store data)")
    print(f"Customer input: {args.query}")

    for mode in modes:
        print(f"\n{'=' * 72}\n{mode.upper()}")
        if mode == "prompt":
            print("Approach: one LLM call; order and policy context are in the prompt.")
            print(f"LLM answer: {run_prompt(args.query, args.provider, args.model)}")
        elif mode == "workflow":
            print("Approach: fixed retrieval steps, then one LLM drafting call.")
            answer, steps = run_workflow(args.query, args.provider, args.model)
            print_workflow_trace(steps)
            print(f"LLM answer: {answer}")
        else:
            print("Approach: the LLM chooses relevant tools and uses their results.")
            agent = build_tool_agent(args.provider, args.model)
            result = agent.invoke(
                {"messages": [HumanMessage(content=args.query)]}
            )
            print_agent_trace(args.query, result["messages"])

    print("\nCOMPARISON")
    print("Prompt   : context supplied -> one LLM response; no tool selection.")
    print("Workflow : application runs the same known steps every time.")
    print("Agent    : model chooses tools based on the request and observations.")


if __name__ == "__main__":
    main()
