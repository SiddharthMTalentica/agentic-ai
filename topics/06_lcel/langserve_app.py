"""LangServe example exposing a small LCEL summary chain."""

import sys
from pathlib import Path

from fastapi import FastAPI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langserve import add_routes

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from llm_call import build_chat_model

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "Summarize the provided text in two concise sentences."),
        ("human", "{text}"),
    ]
)
chain = prompt | build_chat_model() | StrOutputParser()

app = FastAPI(
    title="LCEL Summary API",
    description="A LangServe endpoint for a prompt-model-parser chain.",
    version="1.0.0",
)
add_routes(app, chain, path="/summary")
