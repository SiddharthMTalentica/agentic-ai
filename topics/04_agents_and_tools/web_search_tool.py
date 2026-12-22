"""A DuckDuckGo web-search tool."""

import json

from ddgs import DDGS
from langchain_core.tools import tool
from pydantic import BaseModel, Field


class WebSearchInput(BaseModel):
    query: str = Field(description="A concise web search query.", min_length=1)
    max_results: int = Field(default=3, ge=1, le=5)


class WebSearchError(RuntimeError):
    """Raised when the web search service cannot be reached."""


@tool(args_schema=WebSearchInput)
def web_search(query: str, max_results: int = 3) -> str:
    """Search the public web and return concise titles, URLs, and summaries."""
    try:
        results = DDGS().text(query, max_results=max_results)
    except Exception as error:
        raise WebSearchError(
            "DuckDuckGo search is temporarily unavailable; retry the search once."
        ) from error

    if not results:
        return "No web results were found."

    concise_results = [
        {
            "title": result.get("title", ""),
            "url": result.get("href", ""),
            "summary": result.get("body", ""),
        }
        for result in results
    ]
    return json.dumps(concise_results, ensure_ascii=False)
