#!/usr/bin/env python3
"""Run output-parser and structured-output examples.

Examples:
1. PydanticOutputParser and JsonOutputParser
2. with_structured_output with a Pydantic model or JSON Schema
3. Tool-call and provider-native structured output
4. Pydantic validation and a handled invalid response

The parser and structured-output examples use the configured model.
"""

import argparse
import inspect
import json
import os
import sys
from pathlib import Path
from typing import Literal, get_args, get_origin, get_type_hints

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.output_parsers import JsonOutputParser, PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, ValidationError

from llm_call import build_chat_model

class TrailGuide(BaseModel):
    trail_name: str = Field(description="Trail name.")
    distance_km: float = Field(gt=0, description="Trail distance in kilometers.")
    difficulty: Literal["easy", "moderate", "hard"] = Field(
        description="Trail difficulty."
    )
    highlights: list[str] = Field(description="Notable features along the trail.")


class Recipe(BaseModel):
    name: str = Field(description="Recipe name.")
    prep_minutes: int = Field(gt=0, description="Preparation time in minutes.")
    ingredients: list[str] = Field(description="Main ingredients.")


class SupportDecision(BaseModel):
    category: Literal["account", "billing", "technical"] = Field(
        description="Ticket category."
    )
    priority: Literal["low", "normal", "urgent"] = Field(
        description="How quickly the ticket needs attention."
    )
    next_step: str = Field(description="Recommended next action.")


INVALID_TRAIL = {
    "trail_name": "Broken Ridge",
    "distance_km": 0,
    "difficulty": "easy",
    "highlights": ["rocky overlook"],
}
VALID_TRAIL = {**INVALID_TRAIL, "distance_km": 2.4}
WORKSHOP_SCHEMA = {
    "title": "WorkshopInfo",
    "description": "Details for a beginner art workshop.",
    "type": "object",
    "properties": {
        "title": {"type": "string", "description": "Workshop title."},
        "duration_minutes": {
            "type": "integer",
            "description": "Workshop duration in minutes.",
        },
        "materials": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Materials participants should bring.",
        },
    },
    "required": ["title", "duration_minutes", "materials"],
}


def pydantic_parser_demo(model: BaseChatModel) -> None:
    """Parse one model response into a validated TrailGuide."""
    pydantic_parser = PydanticOutputParser(pydantic_object=TrailGuide)

    pydantic_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Create one trail guide from the facts. Return a JSON object with "
                "values, not a copy of the schema. Use only the supplied facts.\n"
                "{format_instructions}",
            ),
            ("human", "Trail: {trail_name}\nDetails: {details}"),
        ]
    ).partial(format_instructions=pydantic_parser.get_format_instructions())
    result: TrailGuide = (pydantic_prompt | model | pydantic_parser).invoke(
        {
            "trail_name": "Fern Ridge",
            "details": "3.5 km, easy. The path passes through a fern forest "
            "and follows a small stream.",
        }
    )
    print("PydanticOutputParser:", result)


def json_parser_demo(model: BaseChatModel) -> None:
    """Parse a different model response into a standard Python dict."""
    json_parser = JsonOutputParser(pydantic_object=TrailGuide)
    json_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Return a JSON object with trail values, not the schema itself. "
                "Use only the supplied facts.\n{format_instructions}",
            ),
            ("human", "Trail: {trail_name}\nDetails: {details}"),
        ]
    ).partial(format_instructions=json_parser.get_format_instructions())
    result: dict = (json_prompt | model | json_parser).invoke(
        {
            "trail_name": "Coastal Bluff",
            "details": "5.1 km, moderate. The route follows sea cliffs "
            "and overlooks two coves.",
        }
    )
    print("JsonOutputParser:", result)


def validation_demo() -> None:
    """Catch an invalid trail distance and handle it with a valid record."""
    try:
        TrailGuide.model_validate(INVALID_TRAIL)
    except ValidationError as error:
        print("Caught invalid distance:", error.errors()[0]["msg"])
        print("Handled with:", TrailGuide.model_validate(VALID_TRAIL))


def structured_pydantic_demo(model: BaseChatModel) -> None:
    """Use native structured output with a Pydantic model."""
    result: Recipe = model.with_structured_output(Recipe).invoke(
        "Create a simple lentil soup recipe using lentils, carrots, onion, and "
        "vegetable stock. Give a realistic preparation time."
    )
    print("Pydantic structured output:", result)


def structured_json_schema_demo(model: BaseChatModel) -> None:
    """Use native structured output with an explicit JSON Schema."""
    result: dict = model.with_structured_output(WORKSHOP_SCHEMA).invoke(
        "Extract these workshop details: Beginner Watercolor, 90 minutes. "
        "Bring watercolor paper, brushes, and a palette."
    )
    print("JSON Schema structured output:", result)


def strategy_compat_demo(model: BaseChatModel) -> None:
    """Compare native JSON and function-calling output in LangChain 0.3."""
    ticket = (
        "A password-reset email is not arriving; billing is unaffected. "
        "Classify this as account, mark it urgent because a payment is due "
        "today, and recommend resending the reset email."
    )
    print("\nSame ticket and schema; only the output method changes:")

    provider_result = model.with_structured_output(
        SupportDecision, method='json_schema', include_raw=True,
    ).invoke(ticket)

    if provider_result["parsing_error"] is not None:
        raise provider_result["parsing_error"]
    print("Provider raw tool calls:", provider_result["raw"].tool_calls)
    print( "Provider parsed result:", SupportDecision.model_validate(provider_result["parsed"]), )

    tool_result = model.with_structured_output(
        SupportDecision, method="function_calling", include_raw=True,
    ).invoke(ticket)

    if tool_result["parsing_error"] is not None:
        raise tool_result["parsing_error"]
    print( "Function-calling raw tool calls:", tool_result["raw"].tool_calls, )
    print( "Function-calling parsed result:", SupportDecision.model_validate(tool_result["parsed"]), )


def main() -> None:
    cli = argparse.ArgumentParser(description="Run all output-parsing examples.")
    cli.add_argument("--provider", help="Override MODEL_PROVIDER.")
    cli.add_argument("--model", help="Override MODEL_NAME.")
    args = cli.parse_args()

    provider = args.provider or os.getenv("MODEL_PROVIDER")
    model = build_chat_model(provider, args.model)
    pydantic_parser_demo(model)
    json_parser_demo(model)
    structured_pydantic_demo(model)
    structured_json_schema_demo(model)
    validation_demo()
    strategy_compat_demo(model)


if __name__ == "__main__":
    main()
