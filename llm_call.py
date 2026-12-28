"""Shared LangChain chat-model call for all course exercises."""

import argparse
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

load_dotenv(Path(__file__).with_name(".env"), override=True)


def build_chat_model(
    provider: Optional[str] = None,
    model_name: Optional[str] = None,
    temperature: Optional[float] = None,
) -> BaseChatModel:
    """Create the configured chat model for text or structured-output calls."""
    provider = provider or os.getenv("MODEL_PROVIDER")
    model_name = model_name or os.getenv("MODEL_NAME")
    if not provider or not model_name:
        raise ValueError("Set MODEL_PROVIDER and MODEL_NAME in the .env file.")

    if temperature is None:
        temperature = float(os.getenv("MODEL_TEMPERATURE", "0.2"))

    model_options: dict[str, object] = {"temperature": temperature}
    if provider == "ollama":
        model_options["base_url"] = os.getenv(
            "OLLAMA_BASE_URL",
            "http://localhost:11434",
        )
    elif provider == "groq":
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("Set GROQ_API_KEY in the .env file.")
        model_options["api_key"] = api_key

    return init_chat_model(
        model_name,
        model_provider=provider,
        **model_options,
    )


def call_llm(
    messages: Sequence[BaseMessage],
    provider: Optional[str] = None,
    model_name: Optional[str] = None,
    temperature: Optional[float] = None,
) -> str:
    """Call the configured model and return its text response."""
    chat_model = build_chat_model(provider, model_name, temperature)
    response = chat_model.invoke(list(messages))

    if not isinstance(response.content, str):
        raise RuntimeError("The model response did not contain text.")

    return response.content


def main() -> None:
    parser = argparse.ArgumentParser(description="Send a prompt to the .env model.")
    parser.add_argument("prompt", nargs="+", help="The prompt text.")
    parser.add_argument("--system", help="Optional system instruction.")
    parser.add_argument("--provider", help="Override MODEL_PROVIDER from .env.")
    parser.add_argument("--model", help="Override MODEL_NAME from .env.")
    parser.add_argument("--temperature", type=float, help="Override .env temperature.")
    args = parser.parse_args()

    messages: list[BaseMessage] = []
    if args.system:
        messages.append(SystemMessage(content=args.system))
    messages.append(HumanMessage(content=" ".join(args.prompt)))

    answer = call_llm(
        messages,
        provider=args.provider,
        model_name=args.model,
        temperature=args.temperature,
    )
    print(answer)


if __name__ == "__main__":
    main()
