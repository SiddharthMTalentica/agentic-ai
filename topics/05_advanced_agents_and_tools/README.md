# Advanced Agents and Tools

This topic builds on the tools and agent from Topic 04. It demonstrates
reflection, planning, routing, dynamic tool selection, and recovery from model
or tool failures.

## Reflection

Reflection asks a model to check and improve its own draft:

```text
Generate → Critique → Revise
```

The demo writes a workshop notice, checks it for the day, time, room, and
required item, then revises it when anything is missing:

```text
Before: Workshop moved to Wednesday at 2:00 PM.
Critique: Add Room 6 and remind attendees to bring a laptop.
After: Workshop moved to Wednesday at 2:00 PM in Room 6. Bring a laptop.
```

It stops when the critique says `PASS`, or after two revision rounds. Reflection
is useful when there is a clear way to check the result, but each critique and
revision costs another model call.

## Planning and plan-and-execute

Planning breaks a multi-step request into actions before carrying them out.
For “find order A-104 and check its return policy”:

```text
Plan: look up A-104 → get its product category's return policy
Execute: call both lookups → answer using both results
```

This helps when later steps depend on earlier results. For a simple request
such as “What is 12 × 8?”, planning adds overhead; call the calculator
directly. A plan may also need to change when a step returns unexpected data.

The `plan-execute` demo asks the model for two steps: find the cheapest sample
product, then double its price. The executor calls Topic 04's database tool
first and passes the returned price to its calculator tool second.

## Routing and dynamic tool selection

Routing chooses a handler for a request. A simple router might use fixed rules:

| Request type | Handler |
| --- | --- |
| Arithmetic | Calculator |
| Current facts | Web search |
| Sample product data | SQLite query |

Fixed routing is predictable when categories are clear, but a rule can
misclassify an ambiguous request.

With dynamic tool selection, the model chooses from tools at runtime using
their names, descriptions, argument schemas, and the user's request. Topic 04
uses this approach with the calculator, web search, and read-only products
database. The model can also call more than one tool when the answer needs
multiple results. Clear tool descriptions help, but the application must still
validate tool inputs and bound the agent loop.

## Retry and fallback

| Mechanism | What happens | Example |
| --- | --- | --- |
| Model retry | Repeat a failed call to the same model, usually with backoff. | Retry a temporary timeout. |
| Model fallback | Switch to a backup model after the primary fails. | Try `openai/gpt-oss-120b` after the primary's retries are exhausted. |
| Tool retry | Repeat a failed tool call. | Retry a temporary web-search failure once. |

Retry is appropriate for transient failures. Fallback is useful when another
model or tool may succeed. Avoid blindly retrying operations that can cause
duplicate side effects; Topic 04's database tool is read-only.

The model recovery example uses LangChain's built-in middleware:

```python
middleware = [
    ModelFallbackMiddleware(backup_model),
    ModelRetryMiddleware(max_retries=2, on_failure="error"),
]
```

`ModelRetryMiddleware` retries the primary; after those retries fail,
`ModelFallbackMiddleware` tries the backup. The sample backup uses the same
Groq provider, so it cannot recover from a full Groq outage. The
`--mode model-retry` demo deliberately simulates a primary connection failure,
then makes a real request to the backup model. This makes the fallback visible
without depending on an actual outage.

Topic 04 already configures one retry for `web_search`. The tool-retry demo
reuses that agent; it retries only when the search raises its expected error.

## Run the demos

From the project root with `.venv` active and `.env` configured:

```bash
python topics/05_advanced_agents_and_tools/advanced_agents.py
python topics/05_advanced_agents_and_tools/advanced_agents.py --mode reflection
python topics/05_advanced_agents_and_tools/advanced_agents.py --mode plan-execute
python topics/05_advanced_agents_and_tools/advanced_agents.py --mode model-retry
python topics/05_advanced_agents_and_tools/advanced_agents.py --mode tool-retry
```

Run the local tests without a model provider:

```bash
python -m unittest discover -s topics/05_advanced_agents_and_tools -p 'test_*.py'
```
