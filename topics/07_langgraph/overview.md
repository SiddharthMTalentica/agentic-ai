# LangGraph walkthrough overview

The complete Topic 07 implementation and explanations are in
[langgraph_walkthrough.ipynb](./langgraph_walkthrough.ipynb). The `classify`
and `write_reply` nodes call the configured LLM. Conditional edges route to a
local order lookup only after human approval.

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
