# Assignment 1 — Multi-Agent Design Note

## Diagram

```mermaid
flowchart TD
  user[User request] --> supervisor[Supervisor / Planner]
  supervisor --> researcher[Researcher]
  researcher --> analyst[Analyst]
  analyst --> writer[Writer]
  writer --> critic[Critic]
  critic -->|PASS| output[Final answer]
  critic -->|specific feedback| writer
```

## Pattern and rationale

This implementation uses a **supervisor-led subagents pattern**, with explicit
LangGraph nodes for the fixed sequence. A central supervisor creates the plan,
while specialized agents receive isolated context for research, analysis,
writing, and critique.

LangGraph is appropriate because the workflow has ordered dependencies and a
review loop. The subagents-as-tools pattern is also shown separately: the
supervisor agent can call a researcher through a tool and continue from that
result.

## Context and outputs

| Role | Context received | Returned output |
|---|---|---|
| Planner / Supervisor | User request | Ordered plan and task scope |
| Researcher / Executor | Plan and request-specific research question | Findings, sources, and assumptions |
| Analyst / Executor | Findings only | Conclusions and unresolved issues |
| Writer / Executor | Request, findings, and analysis | Draft answer |
| Critic | Original requirements and draft | `PASS` or revision instructions |

## Sequential versus hierarchical control

The primary workflow is sequential because the analysis and draft cannot begin
until earlier stages complete. The supervisor still provides hierarchical
coordination because it owns planning and decides the final form of the
assignment. A critic loop demonstrates that conditional routing can revise
writer output without exposing critique history to every worker.

## Tradeoffs

- **Strength:** clear ownership, predictable ordering, and isolated context.
- **Cost:** multiple model calls, more latency, and possible propagation of a
  worker's weak assumptions.
- **Alternative:** handoffs are better for stateful conversation stages; a
  router is better for independently selecting capabilities; a single agent is
  better for a simple task with only a few tools.
