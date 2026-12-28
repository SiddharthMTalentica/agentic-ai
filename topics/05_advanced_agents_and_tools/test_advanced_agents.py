"""Offline tests for reflection limits and model fallback behavior."""

import unittest

from langchain.agents import create_agent
from langchain.agents.middleware import ModelFallbackMiddleware, ModelRetryMiddleware
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage

from advanced_agents import has_required_details, reflect


class AlwaysFailsModel(FakeListChatModel):
    calls: int = 0

    def _call(self, *args, **kwargs) -> str:
        self.calls += 1
        raise ConnectionError("Simulated model outage.")


class AdvancedAgentsTests(unittest.TestCase):
    def test_reflection_improves_draft_and_stops_on_pass(self):
        def critique(text):
            if "Room 6" in text and "laptop" in text:
                return "PASS"
            return "Add Room 6 and mention a laptop."

        draft, critiques = reflect(
            "Workshop: Wednesday at 2:00 PM.",
            critique=critique,
            revise=lambda text, _: text + " Room 6. Bring a laptop.",
        )
        self.assertIn("Room 6", draft)
        self.assertIn("laptop", draft)
        self.assertEqual(len(critiques), 1)

    def test_reflection_stops_after_two_loops(self):
        calls = 0

        def critique(_):
            nonlocal calls
            calls += 1
            return "Still missing a detail."

        reflect("Incomplete draft.", critique, lambda text, _: text)
        self.assertEqual(calls, 2)

    def test_required_detail_check_accepts_nonbreaking_spaces(self):
        draft = "Wednesday at 2:00\u202fPM in Room\u202f6. Bring a laptop."
        self.assertTrue(has_required_details(draft))

    def test_model_retry_then_fallback(self):
        primary = AlwaysFailsModel(responses=["unused"])
        fallback = FakeListChatModel(responses=["backup response"])
        agent = create_agent(
            model=primary,
            tools=[],
            middleware=[
                ModelFallbackMiddleware(fallback),
                ModelRetryMiddleware(
                    max_retries=1,
                    retry_on=(ConnectionError,),
                    initial_delay=0,
                    max_delay=0,
                    jitter=False,
                    on_failure="error",
                ),
            ],
        )

        result = agent.invoke({"messages": [HumanMessage(content="Say hello.")]})
        final = next(
            message
            for message in reversed(result["messages"])
            if isinstance(message, AIMessage)
        )
        self.assertEqual(primary.calls, 2)
        self.assertEqual(final.content, "backup response")


if __name__ == "__main__":
    unittest.main()
