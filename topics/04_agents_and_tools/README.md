# Agents and Tools

## Choosing an agent approach

An agent is useful when the next step depends on the request or on an earlier
result. If the steps are already known, a fixed workflow is usually simpler.

| Approach | Use it when | Pros | Cons |
| --- | --- | --- | --- |
| Fixed workflow *(not an agent)* | The same known steps apply every time. | Predictable, easy to test, usually lower latency and cost. | Cannot adapt its steps to new requests or results. |
| ReAct / tool-calling agent | The next action depends on the request or a tool result. | Flexible; can gather current or computed information before answering. | Tool choice can be wrong; extra model calls add latency and cost; needs error handling and limits. |
| Router | Requests fit clear, mostly separate categories and should go to one tool or specialist. | Efficient; keeps each route focused. | Misclassification can send work to the wrong route; less suited to cross-category tasks. |
| Plan-and-execute | A task has several dependent steps that benefit from an explicit plan. | Makes complex work easier to inspect and organize. | Planning adds overhead; plans can be wrong or stale as results arrive. |
| Multi-agent / supervisor | Distinct specialist agents need to collaborate on a larger task. | Separates responsibilities and can support parallel work. | Adds coordination, latency, cost, and more failure points. |

These are architectural patterns, not separate LangChain agent classes. Start
with a fixed workflow when possible; use the simplest agent pattern that
handles the uncertainty in the task. This module demonstrates the
ReAct-style tool-calling pattern.

## ReAct and tool calling

ReAct describes an iterative **Thought → Action → Observation** pattern: decide
what to do, take an action, inspect its result, then continue or finish. Tool
calling is the structured model interface for requesting a named tool with
arguments. They are related but not identical: this exercise uses structured
tool calls to implement the loop, rather than a legacy text format such as
`Action:` / `Observation:`. Its trace shows tool calls and results, not private
reasoning traces.

The model chooses from the tool names, descriptions, argument schemas,
conversation, and user request. Clear descriptions and Pydantic field
constraints help, but do not guarantee a correct choice or valid result.
Validate inputs and use tool results instead of assuming success.

LangChain's `@tool` decorator uses type hints and the function docstring to
describe a tool; `args_schema` can add Pydantic validation and field
descriptions. An optional injected `ToolRuntime` provides access to agent
state, trusted run context, or a store. It is not a model-supplied tool
argument. The demo tools are stateless, so they do not need it.

## Demo

Run from the project root after activating `.venv` and configuring `.env`:

```bash
python topics/04_agents_and_tools/agent_and_tools.py
```

| Tool | Implementation | What it does |
| --- | --- | --- |
| `calculator` | [`calculator_tool.py`](./calculator_tool.py) | Applies one operation to explicit operands, with optional additional operations. |
| `web_search` | [`web_search_tool.py`](./web_search_tool.py) | Searches DuckDuckGo for live results; requires internet access. |
| `query_database` | [`database_tool.py`](./database_tool.py) | Runs read-only queries against the local sample SQLite database, [`sample_products.db`](./sample_products.db). |

The runner ([`agent_and_tools.py`](./agent_and_tools.py)) demonstrates all four
calculator operations, a compound calculation, web search, database reads, a
rejected write request, an out-of-scope database request, and an invalid query.
The configured model must support tool calling.

### SQLite read-only examples

The database contains a `products` table with `id`, `name`, `category`, and
`price` columns. It is created and seeded with sample products if the file is
missing. The SQL tool runs one `SELECT` statement at a time and opens the file
in read-only mode. `INSERT`, `UPDATE`, `DELETE`, schema changes, and access to
other tables are rejected without changing the database.

| Request | Example SQL | Expected behavior |
| --- | --- | --- |
| Find the cheapest item | `SELECT name, price FROM products ORDER BY price LIMIT 1` | Returns Notebook at 4.5. |
| Calculate average price | `SELECT AVG(price) FROM products` | Returns the average product price. |
| Ask for employee salaries | `SELECT salary FROM employees` | The tool explains that only sample products are available and suggests product questions. |
| Request an unsupported column | `SELECT discount FROM products` | The tool returns the available columns so the agent can explain the limitation. |
| Try to change a price | `UPDATE products SET price=15.99 WHERE id=3` | Rejected; only read-only `SELECT` queries are allowed. |

If a request is unrelated to products or asks for unavailable data, the agent
does not invent an answer. It describes the available product data and suggests
relevant queries instead.

### Calculator examples and edge cases

| Calculation | Result |
| --- | --- |
| `45 * 323 / 2` | `(45, multiply, 323, additional_operations="divide 2")` → `7267.5`. |
| `12 + 8` | `(12, add, 8)` → `20`. |
| `12 - 8` | `(12, subtract, 8)` → `4`. |
| `12 * 8` | `(12, multiply, 8)` → `96`. |
| `12 / 8` | `(12, divide, 8)` → `1.5`. |
| `-5 + 3` | `(-5, add, 3)` → `-2`. |
| `5 / 0` | Error: division by zero. |
| Non-finite input | Error: inputs must be finite. |
| `1.7e308 * 2` | Error: result exceeds the supported numeric range. |

The Pydantic schema documents both operands and limits each operation to four
choices. The optional comma-separated field handles compound expressions.
`math.isfinite` rejects non-finite inputs and overflowed results.

## Agent loop, errors, and stopping

1. The model receives the user request and available tool definitions.
2. It returns a final answer or requests a tool call.
3. The agent runs the tool and returns its result as an observation.
4. The model uses that result to choose another action or finish.

Known tool exceptions become error messages the model can observe. The prompt
asks it to correct an input and retry once. DuckDuckGo failures get one
automatic retry after a short delay; if that fails, the error is returned to
the model. Each invocation is limited to six model calls and five tool calls.

## Study plan

1. Read the ReAct guide and LangChain Tools guide. Focus on the loop, tool
   descriptions, Pydantic schemas, `ToolRuntime`, and tool results.
2. Work through the OpenTutorial Tools, Bind Tools, and Tool Calling Agent
   notebooks. Follow how the model emits a tool name and arguments, how the
   tool runs, and how its result returns to the model. The notebooks use older
   `AgentExecutor` APIs; use this repository's `create_agent` example for
   current code.
3. Read only the Tool error and Tool retry sections of the middleware guide.
   Run the demo and observe the failed SQLite call, error, corrected call,
   and bounded search retry.

## Resources

1. **MUST · 20 min — [Prompting Guide: ReAct](https://www.promptingguide.ai/techniques/react)**  
   Interleaved reasoning, actions, and observations.
2. **MUST · 40 min — [LangChain: Tools](https://docs.langchain.com/oss/python/langchain/tools)**  
   `@tool`, Pydantic argument schemas, `ToolRuntime`, and tool execution.
3. **MUST · 60 min — [LangChain OpenTutorial: Agent chapter](https://langchain-opentutorial.gitbook.io/langchain-opentutorial/15-agent)**  
   Do the [Tools](https://langchain-opentutorial.gitbook.io/langchain-opentutorial/15-agent/01-tools.md),
   [Bind Tools](https://langchain-opentutorial.gitbook.io/langchain-opentutorial/15-agent/02-bind-tools.md),
   and [Tool Calling Agent](https://langchain-opentutorial.gitbook.io/langchain-opentutorial/15-agent/03-agent.md)
   notebooks. Treat `AgentExecutor` as a legacy API.
4. **REF · 20 min — [LangChain: Prebuilt middleware](https://docs.langchain.com/oss/python/langchain/middleware/built-in)**  
   Read only **Tool error** and **Tool retry**. Error middleware returns
   selected exceptions to the model; retry middleware retries configured
   failures with bounded backoff.

## Out of scope

- Legacy `AgentExecutor` / `initialize_agent` implementation details.
- Every prebuilt tool integration.
- Custom LangGraph `ToolNode` (Topic 7) and async tools (Topic 15).

## Self-check

- When is a fixed workflow preferable to an agent?
- What helps a model choose the right tool?
- How does an agent finish, and how should a tool failure be handled?
