#!/usr/bin/env python3
"""Small examples of reflection and agent recovery."""

import argparse
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Literal

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TOPIC_04_DIR = PROJECT_ROOT / "topics" / "04_agents_and_tools"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(TOPIC_04_DIR))

from langchain.agents import create_agent
from langchain.agents.middleware import ModelFallbackMiddleware, ModelRetryMiddleware
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from agent_and_tools import build_agent as build_topic4_agent, print_trace
from calculator_tool import calculator
from database_tool import query_database
from llm_call import build_chat_model, call_llm

FACTS = (
    "The workshop moved to Wednesday at 2:00 PM, in Room 6. "
    "Attendees should bring a laptop."
)
MAX_REFLECTION_LOOPS = 2
PLAN_TASK = (
    "Find the cheapest product in the sample products database and calculate "
    "twice its price."
)


class Plan(BaseModel):
    steps: list[Literal["find_cheapest_product", "double_price"]] = Field(
        min_length=2,
        max_length=2,
        description=(
            "Exactly two ordered actions: find_cheapest_product, then double_price."
        ),
    )


def has_required_details(draft: str) -> bool:
    normalized = " ".join(draft.casefold().split())
    required = ("wednesday", "2:00 pm", "room 6", "laptop")
    return all(item in normalized for item in required)


def reflect(
    draft: str,
    critique: Callable[[str], str],
    revise: Callable[[str, str], str],
) -> tuple[str, list[str]]:
    """Run at most two critique-and-revision rounds."""
    feedback_history = []
    for _ in range(MAX_REFLECTION_LOOPS):
        feedback = critique(draft).strip()
        if feedback.upper().startswith("PASS"):
            break
        feedback_history.append(feedback)
        draft = revise(draft, feedback)
    return draft, feedback_history


class SimulatedUnavailableModel(FakeListChatModel):
    def _call(self, *args, **kwargs) -> str:
        raise ConnectionError("Simulated primary model failure.")


def run_reflection_demo() -> None:
    draft = call_llm(
        [
            SystemMessage(
                content="Write a short first draft. Mention only the new day and time."
            ),
            HumanMessage(content=FACTS),
        ]
    )

    def critique(text: str) -> str:
        return call_llm(
            [
                SystemMessage(
                    content=(
                        "Check whether the draft includes Wednesday at 2:00 PM, "
                        "Room 6, and a laptop. Reply exactly PASS if complete; "
                        "otherwise name what is missing."
                    )
                ),
                HumanMessage(content=f"Facts: {FACTS}\nDraft: {text}"),
            ]
        )

    def revise(text: str, feedback: str) -> str:
        return call_llm(
            [
                SystemMessage(
                    content="Revise the notice using only the facts provided."
                ),
                HumanMessage(
                    content=f"Facts: {FACTS}\nDraft: {text}\nFeedback: {feedback}"
                ),
            ]
        )

    final_draft, feedback = reflect(draft, critique, revise)
    print(f"Before: {draft}")
    for note in feedback:
        print(f"Critique: {note}")
    print(f"After:  {final_draft}\n\n")
    if not has_required_details(final_draft):
        raise RuntimeError("The final draft is missing a required workshop detail.")


def run_model_recovery_demo() -> None:
    print('START - RUN MODEL RECOVERY DEMO')
    print("Simulating primary failure; retrying, then switching to backup model.")
    fallback_provider = os.getenv("FALLBACK_MODEL_PROVIDER")
    fallback_model = os.getenv("FALLBACK_MODEL")
    if not fallback_provider or not fallback_model:
        raise ValueError(
            "Set FALLBACK_MODEL_PROVIDER and FALLBACK_MODEL in the .env file."
        )

    agent = create_agent(
        model=SimulatedUnavailableModel(responses=["unused"]),
        tools=[],
        middleware=[
            ModelFallbackMiddleware(
                build_chat_model(
                    provider=fallback_provider,
                    model_name=fallback_model,
                )
            ),
            ModelRetryMiddleware(
                max_retries=1,
                retry_on=(ConnectionError,),
                initial_delay=0.25,
                max_delay=0.25,
                jitter=False,
                on_failure="error",
            ),
        ],
    )
    result = agent.invoke(
        {"messages": [HumanMessage(content="Reply with greeting.")]}
    )
    print(result["messages"][-1].content)
    print('END - RUN MODEL RECOVERY DEMO')


def run_topic4_tool_retry_demo() -> None:
    print("START - RUN TOPIC 4 TOOL RETRY DEMO")
    agent = build_topic4_agent()
    result = agent.invoke(
        {
            "messages": [
                HumanMessage(content="Search for the latest president of chatgpt release.")
            ]
        }
    )
    print_trace(result["messages"])
    print("END - RUN TOPIC 4 TOOL RETRY DEMO")

def run_plan_execute_demo() -> None:
    print("START - RUN PLAN EXECUTE DEMO")
    
    print(f"Task: {PLAN_TASK}")
    print("Planning: asking the LLM to choose and order the available actions...")
    planner = build_chat_model().with_structured_output(Plan)
    plan = Plan.model_validate(
        planner.invoke(
            [
                SystemMessage(
                    content=(
                        "Plan the task using exactly these actions in this order: "
                        "find_cheapest_product, then double_price."
                    )
                ),
                HumanMessage(content=PLAN_TASK),
            ]
        )
    )
    expected_steps = ["find_cheapest_product", "double_price"]
    if plan.steps != expected_steps:
        raise RuntimeError("The planner returned actions in the wrong order.")

    print(f"LLM plan: {' -> '.join(plan.steps)}")

    labels = {
        "find_cheapest_product": "Find the cheapest product.",
        "double_price": "Double its price.",
    }
    print("Executing plan:")
    for number, step in enumerate(plan.steps, start=1):
        print(f"  {number}. {labels[step]}")

    product = None
    doubled_price = None
    for number, step in enumerate(plan.steps, start=1):
        if step == "find_cheapest_product":
            sql = (
                "SELECT name, price FROM products "
                "ORDER BY price ASC LIMIT 1"
            )
            print(f"\nStep {number}: calling query_database")
            print(f"  Input SQL: {sql}")
            result = json.loads(
                query_database.invoke(
                    {"sql": sql}
                )
            )
            if not result["rows"]:
                raise RuntimeError("The products database returned no products.")
            product = result["rows"][0]
            print(f"  Tool result: {product}")
        else:
            if product is None:
                raise RuntimeError(
                    "The product must be found before its price is doubled."
                )
            print(f"\nStep {number}: calling calculator")
            print(
                "  Input: "
                f"first_number={product['price']}, "
                "operation='multiply', second_number=2"
            )
            doubled_price = calculator.invoke(
                {
                    "first_number": product["price"],
                    "operation": "multiply",
                    "second_number": 2,
                }
            )
            print(f"  Tool result: {doubled_price}")

    if product is None or doubled_price is None:
        raise RuntimeError("The plan did not produce all required results.")
    print(
        f"Final answer: {product['name']} costs {product['price']}; "
        f"twice its price is {doubled_price}."
    )
    print("END - RUN PLAN EXECUTE DEMO")

def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Topic 05 examples.")
    parser.add_argument(
        "--mode",
        choices=("all", "reflection", "plan-execute", "model-retry", "tool-retry"),
        default="all",
    )
    mode = parser.parse_args().mode
    demos = {
        "reflection": run_reflection_demo,
        "plan-execute": run_plan_execute_demo,
        "model-retry": run_model_recovery_demo,
        "tool-retry": run_topic4_tool_retry_demo,
    }

    if mode == "all":
        for demo in demos.values():
            demo()
    else:
        demos[mode]()


if __name__ == "__main__":
    main()
