# 08 - Multi-Agent Systems

This topic builds a supervisor-led research workflow and compares multi-agent
coordination patterns.

## Notebook

- [multi_agent.ipynb](./multi_agent.ipynb) demonstrates:
  - A sequential `Supervisor -> Researcher -> Analyst -> Writer -> Critic`
    LangGraph workflow.
  - A conditional edge that sends critique feedback back to the writer.
  - Subagents exposed as tools under a central supervisor.
  - Context isolation for each role.
  - Graph, state, and model-call tracing.

The notebook uses the project `.venv` and the provider/model configured in
`.env`. Open it from the repository root. LangSmith traces are not printed as
notebook output: when `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` is set,
look in the LangSmith project printed by the setup cell. The notebook loads
`.env` before constructing the model, so restart the kernel and rerun the
notebook from the top after changing tracing settings. Its two invocations add
`thread_id` metadata to group graph and subagent runs in LangSmith's Threads
view, as well as LangGraph's `configurable.thread_id`. The graph has no
checkpointer, so the configurable ID does not persist graph state; the metadata
is what groups traces in LangSmith.

## Pattern decision

Use a **subagents-as-tools supervisor** for this assignment. It gives the
workflow centralized control while keeping research, analysis, and writing
contexts separate. LangGraph nodes implement the fixed sequential workflow;
the separate subagent demo shows how an agent can invoke specialized agents
through tools.

| Pattern | Control | Context | State | Best fit |
|---|---|---|---|---|
| Subagents | Central supervisor | Isolated worker contexts | Main agent owns conversation state | Domain-specific workers and centralized workflow |
| Handoff | Active agent changes | State carries to the next agent | Shared or persisted state | Multi-stage conversations |
| Router | Classification step | Specialized agent context | Usually short-lived | Selecting one or more handlers |
| Custom LangGraph workflow | Explicit nodes and edges | Per-state field or isolated prompts | Typed state plus optional checkpointer | Deterministic sequences and review loops |

## Agent roles

| Role | Receives | Produces | Category |
|---|---|---|---|
| Supervisor / planner | User request | A short ordered plan | Planner |
| Researcher | Request-specific research task | Findings and assumptions | Executor |
| Analyst | Findings | Conclusions and unresolved issues | Executor |
| Writer | Request, findings, and analysis | Draft or revised answer | Executor |
| Critic | Draft and original requirements | `PASS` or specific feedback | Critic |

## Context isolation

Each agent should receive only the information needed for its task:

- The researcher does not need the final writing format or critique history.
- The analyst does not need raw conversation history.
- The writer receives the request, findings, and analyst conclusions.
- The critic receives the requirements and final draft, not the worker histories.

This prevents irrelevant context from increasing cost and reduces the chance
that an agent copies weak assumptions or hidden notes into the answer.

## Agent as a tool versus subagent

Use an **agent as a subagent** when the worker needs to plan several tool calls
or reason over a bounded domain. Use an **agent as a tool** in this architecture
as a callable specialization: a supervisor supplies a focused task and receives
a result.

Do not split a simple calculator, database lookup, or deterministic operation
into a separate agent. A normal tool is cheaper, faster, and easier to test.

Use a single agent instead of a multi-agent workflow when one prompt and a few
tools can complete the task reliably.

## Key questions

- **Supervisor vs. handoff:** A supervisor retains control and delegates work
  (for example, a research coordinator asks a researcher for findings, then
  combines the result). With a handoff, the active agent changes (for example,
  a support agent transfers a billing issue to a billing specialist who
  continues with the user).
- **Why isolate context?** Give each agent only task-relevant information to
  reduce noise and token use, and limit irrelevant details or unsupported
  assumptions affecting its response.
- **Agent as a tool or subagent?** Expose an agent as a tool when a supervisor
  needs a focused capability and a result. Use a subagent when the worker needs
  its own multi-step reasoning, tools, or specialized context. Use an ordinary
  tool for simple deterministic operations.

## Design note

See [design_note.md](./design_note.md) for the assignment summary and architecture
diagram.
