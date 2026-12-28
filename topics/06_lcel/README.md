# 06 — LCEL

## Start here

Open [LCEL.ipynb](./LCEL.ipynb) in VS Code, select the project `.venv` Python
kernel, and run the cells in order. Model calls use the provider configured in
the project `.env`; keep credentials there rather than in notebook cells.

## What LCEL gives you

LCEL composes prompts, models, parsers, and Python functions as Runnables.
The `|` operator creates a `RunnableSequence`: each step receives the previous
step's output. A common pattern is:

```python
prompt | model | StrOutputParser()
```

The parser controls the final value's shape. For example, `StrOutputParser`
returns text, while a prompt returns messages. This matters when handling
streamed chunks or passing results to the next step.

## LCEL functions: what and when

| Function | What it does | Use it when | Pros | Tradeoffs |
|---|---|---|---|---|
| `prompt \| model \| parser` (`RunnableSequence`) | Passes each step's output to the next. | The work is a clear, ordered pipeline. | Compact, readable composition; each step is reusable. | Input/output types must line up; debugging a long chain can be harder than separate calls. |
| `invoke` | Runs once and returns the completed result. | You have one input and need the final value. | Simplest way to run a chain. | Waits for the full result. |
| `batch` | Runs the same chain for multiple inputs. | Inputs are independent and can be processed together. | Less calling code; can run requests concurrently. | Uses more resources and provider rate limits; set `max_concurrency` when needed. |
| `stream` | Yields output chunks as they arrive. | You want to display a response progressively. | Lower perceived wait; useful for interactive output. | Consumers must handle partial chunks; not every component can stream meaningful output. |
| `RunnableParallel` | Runs named branches on the same input and returns a dictionary. | You need independent results, such as a summary and keywords. | Branches can run concurrently; output is grouped by name. | Branches should not depend on each other's result; concurrency can add resource usage. |
| `RunnablePassthrough` | Passes input through unchanged. | A later step needs the original input alongside derived values. | Preserves data without writing a custom function. | Does not transform or validate the input. |
| `RunnableLambda` | Wraps a Python function as a Runnable. | You need a small custom transformation or routing check. | Easy way to add application-specific logic. | Keep functions quick and predictable; complex reusable logic may deserve a named class. |
| `RunnableBranch` | Selects the first matching condition and runs its branch; otherwise runs a default. | You have simple condition-based routing. | Makes a few routes explicit in one chain. | Many or nested routes become difficult to read; use a graph or normal Python routing for complex flow. |
| Custom `Runnable` | Defines a reusable component by implementing `invoke`. | A transformation needs its own reusable behavior, configuration, or state. | Full control and a clear component boundary. | More code; implement only when a lambda is no longer clear or sufficient. |
| `configurable_alternatives` | Lets the caller choose among named Runnable/model alternatives at runtime. | The caller should select a model or strategy explicitly. | Switch choices without rebuilding the chain. | Selection must be passed in config; it does not automatically recover from errors. |
| `with_fallbacks` | Tries another Runnable when the primary raises an eligible error. | You want automatic recovery from specified failures. | Adds a simple recovery path around a chain. | Fallbacks add latency/cost and should be limited to appropriate exceptions. |

Prefer the simplest Runnable that expresses the flow: use `RunnableLambda` for
small functions, a custom `Runnable` for reusable components, and
`RunnableBranch` for a few simple routes.

## LCEL or LangGraph?

Use LCEL for mostly linear pipelines, parallel steps, and simple routing.
Choose LangGraph when a workflow needs loops, persistent state, checkpointing,
or human approval. LCEL chains can also be used as individual graph steps.

## LangServe example

The final notebook section exposes a chain as a REST API with LangServe.
LangServe is deprecated upstream, so this is for learning how Runnables map to
API endpoints, not a recommendation for a new production service.

Start the example server from the repository root:

```bash
uvicorn --app-dir topics/06_lcel langserve_app:app --reload
```

Open `http://127.0.0.1:8000/docs` to inspect the generated API docs, or
`http://127.0.0.1:8000/summary/playground/` to try the chain.
