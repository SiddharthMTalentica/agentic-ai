# Agent Fundamentals

## What this topic is

An agent uses a language model to choose actions, often by calling tools. Use a
fixed workflow instead when the steps are already known; use a prompt when a
single model response is enough.

## Concepts in scope

| Topic | What it means | Use it when | Pros | Cons |
| --- | --- | --- | --- | --- |
| Prompt vs. workflow vs. agent | A prompt gives instructions for one model response; a workflow follows fixed steps; an agent chooses its next action. | Choose a prompt for one response, a workflow for predictable steps, or an agent when the next step depends on the request or a tool result. | Agents can adapt and use tools without hard-coding every route. | Agents add latency, cost, and less predictable behavior. A workflow is usually better when the steps are known. |
| Agent loop and stopping | The model decides, may call a tool, observes its result, and decides again. The loop stops when it returns a final answer or reaches its iteration limit. | The task needs information or an action beyond the model's own response. | Tool results can ground answers in computed or current data. | Poor tool choices or repeated calls can waste time; bound iterations and inspect the trace. |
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
agent loop is bounded to five iterations. The workflow and agent both use
LangChain tools; the workflow calls them in a fixed order, while the agent
chooses based on the request. Prompt and workflow drafting use the shared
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

The project currently uses LangChain 0.3.x and Python 3.9, so this exercise
uses LangChain's classic `create_tool_calling_agent` and `AgentExecutor` APIs.

## How Agent Creation Works

The demo is built from the following parts:

```python
prompt = ChatPromptTemplate.from_messages([
    ("system", AGENT_SYSTEM_PROMPT),
    ("human", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad"),
])

agent = create_tool_calling_agent(model, tools, prompt)

executor = AgentExecutor(
    agent=agent,
    tools=tools,
    max_iterations=5,
    return_intermediate_steps=True,
)
```

### `create_tool_calling_agent`

`create_tool_calling_agent` builds the runnable that decides whether to call a
tool. It combines:

1. The chat model.
2. The tools available to the model.
3. A prompt runnable that describes the rules and accepts the user input.

It does not execute tools directly. The model produces a native tool call, and
`AgentExecutor` carries out the tool and sends the result back to the model.

Use this approach when the model supports structured function or tool calling.
It is the approach used in this module.

### `AgentExecutor`

`AgentExecutor` runs the agent loop. Its main responsibilities are:

- Invoke the model with the current input and scratchpad.
- Execute a tool selected by the model.
- Add tool observations to the scratchpad.
- Invoke the model again when another step is needed.
- Stop at a final answer or at `max_iterations`.

`return_intermediate_steps=True` keeps the tool calls and observations so the
demo can print a readable trace. `max_iterations=5` protects the exercise from
an endless tool-calling loop.

### Runnable Prompt

A `ChatPromptTemplate` is a LangChain `Runnable`. This means it can be passed
directly to `create_tool_calling_agent`, like this:

```python
prompt = ChatPromptTemplate.from_messages([
    ("system", "Use tools only when the question requires them."),
    ("human", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad"),
])
```

You can compose or transform prompt runnables when needed. For example:

```python
prompt = ChatPromptTemplate.from_messages([
    ("system", "Use tools only when the question requires them."),
    ("human", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad"),
])

# The prompt is already a runnable and can be passed directly.
agent = create_tool_calling_agent(model, tools, prompt)
```

Do not add ReAct-style text such as `Thought`, `Action`, or `Final Answer` for
this tool-calling API. Native tool calls are handled as structured messages.

### `MessagesPlaceholder(variable_name="agent_scratchpad")`

This placeholder reserves a position in the prompt for intermediate messages
created during the current agent run. `AgentExecutor` supplies the scratchpad
automatically; the call itself only needs `{"input": user_question}`.

Conceptually, the prompt becomes:

```text
System prompt
User input
Tool-call history and tool observations
```

For a two-tool request, the scratchpad may contain entries like:

```text
AI: call lookup_order(order_id="A-104")
Tool: order status and delivery data
AI: call get_return_policy(category="electronics")
Tool: electronics return policy
```

The scratchpad supplies short-term context to the model within the current
agent run. It is not persistent long-term memory.

## Different Ways to Create an Agent

| Approach | How it decides | Tool execution | Best fit |
| --- | --- | --- | --- |
| `create_tool_calling_agent` | Structured native tool calls | `AgentExecutor` | Modern tool-capable models |
| `create_react_agent` | `Thought`, `Action`, `Action Input`, and `Observation` text | `AgentExecutor` | Older or non-native-tool-calling models |
| LangGraph agent | State graph or prebuilt ReAct graph | LangGraph runtime | Stateful, branching, retry, or approval workflows |
| Manual loop | Your code inspects model tool calls | Your code | Custom control or learning |

The ReAct pattern can be created in LangChain as:

```python
from langchain.agents import AgentExecutor, create_react_agent

agent = create_react_agent(model, tools, react_prompt)
executor = AgentExecutor(agent=agent, tools=tools)
```

For a LangGraph ReAct-style agent:

```python
from langgraph.prebuilt import create_react_agent

agent = create_react_agent(model=model, tools=tools)
result = agent.invoke({
    "messages": [{"role": "user", "content": "Where is order A-104?"}]
})
```

This module uses the tool-calling agent approach because it makes the model,
prompt, tool calls, observations, and stopping behavior easy to see.

## Further reading

1. [Anthropic — Building effective agents](https://www.anthropic.com/engineering/building-effective-agents)
   Read the workflows vs. agents, when not to build an agent, and augmented LLM
   sections.
2. [LangChain — Agents](https://docs.langchain.com/oss/python/langchain/agents)
   Read core components, the agent loop, invoke, and stream.
3. [LangChain — Tools](https://docs.langchain.com/oss/python/langchain/tools)
   Read the basic `@tool` definition.

Middleware, dynamic models, structured output, Deep Agents, multi-agent
systems, and deployment are outside this topic's scope.
