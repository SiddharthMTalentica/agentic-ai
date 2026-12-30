# 07 — LangGraph

## Notebook walkthroughs

Open either notebook in VS Code, select the project `.venv` kernel, and run
cells in order. Set the model provider and credentials in the project `.env`
first.

- [langgraph_walkthrough.ipynb](./langgraph_walkthrough.ipynb) builds the
  order-approval graph. Its `classify` and `write_reply` nodes call the LLM;
  conditional edges route the request and ensure the order lookup runs only
  after approval. It also shows state, reducers, checkpointing, and streaming.
- [chat_assistant_memory.ipynb](./chat_assistant_memory.ipynb) builds a chat
  assistant with SQLite-backed thread checkpoints, a per-thread summary, and a
  shared per-user summary. After more than six active messages, it summarizes
  earlier messages and updates both memory scopes. It also demonstrates
  optional LangSmith tracing.

The chat notebook creates `chat_assistant_memory.sqlite` on first run. It is
ignored by Git. Reuse a stable `thread_id` to resume that conversation after a
kernel restart. A new thread starts with no thread transcript or thread
summary, but loads the same user's summary when given the same `user_id`.
The notebook builds the effective checkpoint ID from the user ID and local
thread name, and rejects a saved thread whose owner does not match the request.
This prevents one user's thread history from being reused by another user.

To enable LangSmith, add `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY`, and
`LANGSMITH_PROJECT` to `.env`. Traces may contain conversation content; enable
tracing only when that data can be sent to LangSmith.

## LangChain or LangGraph?

They work well together; they are not mutually exclusive. LangChain provides
model, prompt, and tool integrations plus higher-level agent abstractions.
LangGraph provides explicit orchestration for workflows that need control over
state and execution.

| | LangChain | LangGraph |
|---|---|---|
| Best for | Linear chains, retrieval flows, and common agent loops. | Workflows with branches, cycles, persistent state, or approval steps. |
| Strengths | Quick to compose; many ready-made integrations and components. | Explicit control flow; checkpointing, resumability, streaming, and human review. |
| Tradeoffs | Complex control flow may become hard to express in one chain or agent configuration. | More setup: define state, nodes, edges, and persistence behavior. |
| Typical choice | Start here when a prompt/model/tool sequence solves the task. | Choose this when the application must control exactly what runs next or resume later. |

Use LangChain components inside LangGraph nodes when useful. For example, the
chat notebook calls a LangChain chat model from its graph nodes.

## Core LangGraph concepts

- **State:** The shared data passed between nodes, such as messages, a summary,
  or a user ID. A node returns only the fields it updates.
- **Reducer:** Defines how an update combines with existing state. A field
  without a reducer is replaced; `MessagesState` uses `add_messages` to append
  messages and match updates by message ID.
- **Node:** A Python function that reads state and returns an update. Nodes can
  call an LLM, perform deterministic logic, or access a database.
- **Edge:** Connects nodes. A normal edge always chooses the same next node; a
  conditional edge chooses a destination based on current state.

## Short-term and persistent memory

| Memory | In this module | Scope and lifetime | Use it for |
|---|---|---|---|
| Thread memory | SQLite checkpointer plus `thread_id`; older active messages are summarized into a thread summary. | One thread; resumes after kernel restarts. | Conversation context and resuming a particular conversation. |
| User memory | Compact summary stored in SQLite and loaded using `user_id`. | Shared across that user's threads and kernel restarts. | Durable preferences and facts that should carry between conversations. |

These are different kinds of data: the checkpointer saves each thread's graph
state, while the application-level table shares a user summary across threads.
Summarizing trims the active message list sent through the graph, but SQLite
checkpoints can still retain earlier snapshots and messages. Real applications
need explicit retention, deletion, and privacy policies. This local SQLite
example is not a production multi-user memory service.

## Human-in-the-loop

Use `interrupt()` when a person must review a decision before the graph
continues, such as approving a tool call. A checkpointer saves the paused
state; `thread_id` identifies it when resuming. The caller inspects the
interrupt payload, then resumes with `Command(resume="approve")` or
`Command(resume="reject")`. A conditional edge sends approval to the tool and
rejection around it. Without a checkpointer, the run can pause but cannot
resume from saved state.

## Graph flow

```mermaid
flowchart TD
  startNode([START]) --> classify["classify — LLM"]
  classify -->|order id found| propose_lookup
  classify -->|no order id| writeReply["write_reply — LLM"]
  propose_lookup --> await_approval["await_approval — interrupt"]
  await_approval -->|approve| lookup_order["lookup_order — Python"]
  await_approval -->|reject| writeReply
  lookup_order --> writeReply
  writeReply --> endNode([END])
```

The walkthrough uses `MemorySaver` to checkpoint the paused graph in memory.
Resume with the same `thread_id`; use a new id for a separate conversation.
The notebook also demonstrates reducers, streaming node updates, rejecting a
lookup, and editing checkpoint state before resuming.

## Academy resources

- [Intro to LangGraph course](https://academy.langchain.com/courses/intro-to-langgraph):
  complete Modules 1–3 (graph basics, state and memory, streaming, and
  human-in-the-loop).
- [LangChain Academy code repository](https://github.com/langchain-ai/langchain-academy):
  use the notebooks for the corresponding lessons.

Deployment and LangGraph Platform setup are outside this topic's scope. The
SQLite example demonstrates local per-thread checkpointing and an
application-managed user summary; the Academy course covers LangGraph Store
and broader long-term-memory patterns later.
