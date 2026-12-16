"""Compare prompt techniques for classifying product feedback."""

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.prompts import (
    ChatPromptTemplate,
    FewShotChatMessagePromptTemplate,
    PromptTemplate,
)

PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from llm_call import call_llm


PROMPT_DETAILS = {
    "context": "You classify customer feedback about headphones.",
    "constraints": "Choose positive, negative, or mixed. Use only the given feedback.",
    "output_format": (
        "Return one JSON object with string keys sentiment, reason, next_step. "
        "Do not add markdown or extra text."
    ),
}
FEEDBACK = "The headphones sound excellent, but the left ear stopped working after a week."
SYSTEM_PROMPT = "{context}\nConstraints: {constraints}\n{output_format}"
REQUIRED_KEYS = ("sentiment", "reason", "next_step")



def create_zero_shot_messages(feedback: str) -> list[BaseMessage]:
    """Use a PromptTemplate without examples."""
    prompt = PromptTemplate(
        template=(
            "{context}\nTask: Classify sentiment and suggest a support action.\n"
            "Constraints: {constraints}\nFeedback: {feedback}\n{output_format}"
        ),
        input_variables=["feedback"],
        partial_variables=PROMPT_DETAILS,
    )
    return [HumanMessage(content=prompt.format(feedback=feedback))]


def create_role_prompt_messages(feedback: str) -> list[BaseMessage]:
    """Put stable instructions in system and the review in human."""
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", "Classify this feedback and suggest a support action:\n{feedback}"),
        ]
    ).partial(**PROMPT_DETAILS)
    return prompt.format_messages(feedback=feedback)


def create_few_shot_messages(feedback: str) -> list[BaseMessage]:
    """Add example human and AI messages to the chat prompt."""

    EXAMPLES = [
        {
            "feedback": "The sound is clear and the battery lasts all day.",
            "answer": (
                '{"sentiment":"positive","reason":"The sound and battery are good.",'
                '"next_step":"Thank the customer."}'
            ),
        },
        {
            "feedback": "One side stopped working and support has not replied.",
            "answer": (
                '{"sentiment":"negative","reason":"The product failed and support '
                'has not replied.","next_step":"Offer troubleshooting or a replacement."}'
            ),
        },
    ]

    example_template = ChatPromptTemplate.from_messages(
        [("human", "{feedback}"), ("ai", "{answer}")]
    )
    examples = FewShotChatMessagePromptTemplate(
        example_prompt=example_template,
        examples=EXAMPLES,
        input_variables=[],
    )
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            examples,
            ("human", "Classify this feedback:\n{feedback}"),
        ]
    ).partial(**PROMPT_DETAILS)
    return prompt.format_messages(feedback=feedback)


def create_chain_of_thought_messages(feedback: str) -> list[BaseMessage]:
    """Ask for careful reasoning but only a short final answer."""
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Consider the evidence carefully. Return only the required JSON "
                "with a brief reason, not step-by-step reasoning.\n" + SYSTEM_PROMPT,
            ),
            ("human", "Classify this feedback:\n{feedback}"),
        ]
    ).partial(**PROMPT_DETAILS)
    return prompt.format_messages(feedback=feedback)


def format_response(response: str) -> str:
    """Pretty-print a JSON object, even if the model adds surrounding text."""
    decoder = json.JSONDecoder()
    for start, character in enumerate(response):
        if character != "{":
            continue
        try:
            data, end = decoder.raw_decode(response[start:])
        except json.JSONDecodeError:
            continue
        if not isinstance(data, dict):
            continue

        result = json.dumps(data, indent=2, ensure_ascii=False)
        missing = [key for key in REQUIRED_KEYS if key not in data]
        if missing:
            result += f"\n\nMissing keys: {', '.join(missing)}."
        if response[:start].strip() or response[start + end :].strip():
            result += "\n\nNote: extra text outside the JSON object was omitted."
        return result

    return f"Invalid JSON response:\n{response.strip()}"


def show_messages(messages: list[BaseMessage]) -> None:
    """Print messages in the role/content dictionary format."""
    roles = {"human": "user", "ai": "assistant"}
    for message in messages:
        role = roles.get(message.type, message.type)
        print({"role": role, "content": message.content})


def compare_techniques(
    provider: Optional[str],
    model_name: Optional[str],
    show_prompts: bool,
    include_cot: bool,
) -> None:
    techniques = [
        ("Zero-shot", create_zero_shot_messages),
        ("Role prompt", create_role_prompt_messages),
        ("Few-shot", create_few_shot_messages),
    ]

    print("\nModel output comparison:")
    for name, build_prompt in techniques:
        messages = build_prompt(FEEDBACK)
        if show_prompts:
            print(f"\n{name} messages:")
            show_messages(messages)

        response = call_llm(messages, provider=provider, model_name=model_name)
        print(f"\n{name}:")
        print(format_response(response))

    if include_cot:
        messages = create_chain_of_thought_messages(FEEDBACK)
        response = call_llm(messages, provider=provider, model_name=model_name)
        print("\nOptional Chain-of-Thought:")
        print(format_response(response))

def main() -> None:
    parser = argparse.ArgumentParser(description="Compare prompts using the model in .env.")
    parser.add_argument("--provider", help="Override MODEL_PROVIDER from .env.")
    parser.add_argument("--model", help="Override MODEL_NAME from .env.")
    parser.add_argument("--show-prompts", action="store_true")
    parser.add_argument("--include-cot", action="store_true")
    args = parser.parse_args()

    compare_techniques(args.provider, args.model, args.show_prompts, args.include_cot)


if __name__ == "__main__":
    main()
