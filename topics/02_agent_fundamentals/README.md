# Agent Fundamentals

## What this topic is

An agent uses a language model to choose actions, often by calling tools. Use a
fixed workflow instead when the steps are already known; use a prompt when a
single model response is enough.

## Concepts in scope

| Topic | What it means | Use it when | Pros | Cons |
| --- | --- | --- | --- | --- |
| Prompt vs. workflow vs. agent | A prompt gives instructions for one model response; a workflow follows fixed steps; an agent chooses its next action. | Choose a prompt for one response, a workflow for predictable steps, or an agent when the next step depends on the request or a tool result. | Agents can adapt and use tools without hard-coding every route. | Agents add latency, cost, and less predictable behavior. A workflow is usually better when the steps are known. |
| Agent loop and stopping | The model decides, may call a tool, observes its result, and decides again. The loop stops when it returns a final answer or reaches a configured call limit. | The task needs information or an action beyond the model's own response. | Tool results can ground answers in computed or current data. | Poor tool choices or repeated calls can waste time; bound model and tool calls and inspect the trace. |
| Model, tools, and system prompt | The model selects actions, tools perform specific operations, and the system prompt sets rules. Together, they augment a language model with capabilities and context. | Give an agent narrow, well-described tools for work it cannot reliably do from text alone. | Small tools are reusable and let the model delegate exact work. | Tools add complexity and need clear permissions, input validation, and failure handling. |
| Planning vs. execution | Planning chooses or orders steps; execution performs them. An agent may plan ahead or decide one step at a time. | Use explicit planning for multi-step tasks; execute directly for a simple calculation or lookup. | Planning can clarify dependencies and next actions. | Plans can be wrong or stale; planning is unnecessary overhead for straightforward tasks. |
| Short-term vs. long-term memory | Short-term memory is context retained during a conversation or run; long-term memory persists useful information across runs. | Short-term memory supports follow-ups; long-term memory supports continuity between sessions. | Relevant memory reduces repeated context and supports continuity. | Memory can be stale, irrelevant, or sensitive. The demo stores no persistent memory. |
| Reflection and retries | Reflection checks an outcome against the goal; a retry repeats or adjusts an action after a recoverable failure. | Use when failures or incomplete results can be detected and safely corrected. | Bounded retries can recover from transient errors or improve a verifiable result. | Retries may repeat side effects, and reflection adds cost. The demo has no automatic retries. |

Memory, reflection, and retries are conceptual only in this module.

## Exercise

[`agent_fundamentals.py`](./agent_fundamentals.py) runs three comparable
customer-support examples using an LLM:

1. **Prompt:** one LLM call with order and policy details supplied in the prompt.
2. **Workflow:** fixed steps look up the order and return policy, then an LLM
   drafts a response from those results.
3. **Agent:** the LLM chooses which lookup tools to call and uses their results
   to respond. Its trace prints each tool call, result, and final answer.

The order and policy are local sample data, not a live store connection. The
agent is bounded to five tool calls and six model calls. The workflow and agent
both use LangChain tools; the workflow calls them in a fixed order, while the
agent chooses based on the request. Prompt and workflow drafting use the shared
`llm_call.py` helper.

Run from the project root after activating `.venv` and configuring `.env`:

```bash
python topics/02_agent_fundamentals/agent_fundamentals.py
python topics/02_agent_fundamentals/agent_fundamentals.py --mode prompt
python topics/02_agent_fundamentals/agent_fundamentals.py --mode workflow
python topics/02_agent_fundamentals/agent_fundamentals.py --mode agent
```

The default `all` mode makes multiple model calls. Each individual mode is
available when you want to inspect one approach at a time. Change the customer
question with `--query`; the included sample data only contains order `A-104`.

The exercise uses LangChain v1's `create_agent` API. It returns a compiled
agent graph whose `messages` state includes the model's tool calls and each
tool's result.

## How Agent Creation Works

The demo creates an agent from a model, tools, and a system prompt:

```python
from langchain.agents import create_agent
from langchain.agents.middleware import (
    ModelCallLimitMiddleware,
    ToolCallLimitMiddleware,
)
from langchain_core.messages import HumanMessage

agent = create_agent(
    model=model,
    tools=tools,
    system_prompt=AGENT_SYSTEM_PROMPT,
    middleware=[
        ModelCallLimitMiddleware(run_limit=6, exit_behavior="end"),
        ToolCallLimitMiddleware(run_limit=5, exit_behavior="end"),
    ],
)
result = agent.invoke({"messages": [HumanMessage(content=user_question)]})
```

`create_agent` builds the model/tool loop. The model decides whether to call a
tool; the agent runtime executes it, adds the result to the message history,
and calls the model again until it returns a final answer. The returned state
contains the full conversation under `result["messages"]`.

The system prompt sets the agent's rules, while tool docstrings describe each
tool's purpose and inputs. Middleware bounds execution to six model calls and
five tool calls; reaching a limit ends the run with a clear message.

For a two-tool request, the message history may contain entries like:

```text
AIMessage: call lookup_order(order_id="A-104")
ToolMessage: order status and delivery data
AIMessage: call get_return_policy(category="electronics")
ToolMessage: electronics return policy
AIMessage: final response
```

These messages provide short-term context within the current run. They are not
persistent long-term memory.

## Different Ways to Create an Agent

| Approach | How it decides | Tool execution | Best fit |
| --- | --- | --- | --- |
| `create_agent` | Structured native tool calls | LangChain agent runtime | Standard tool-using agents |
| Custom LangGraph graph | Explicit state and transitions | LangGraph runtime | Stateful, branching, retry, or approval workflows |
| Manual loop | Your code inspects model tool calls | Your code | Custom control or learning |

This module uses `create_agent` because it makes the model, tools, tool-call
messages, observations, and stopping behavior easy to see.

