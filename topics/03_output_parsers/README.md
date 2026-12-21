# Output Parsers

## What this topic is

An output parser turns model output into a useful Python value. Structured
output adds a schema and validation so downstream code can rely on the result's
shape and types instead of trusting a request to "return JSON".

## Concepts in scope

| Topic | What it means | Use it when | Pros | Cons |
| --- | --- | --- | --- | --- |
| Pydantic model and JSON Schema | A Pydantic model declares typed fields, constraints, and descriptions; it can generate JSON Schema. | Your app needs required fields and enforceable value rules. | Describes the contract and validates data at runtime. | Does not prove a response is factually correct; invalid values must be handled. |
| `PydanticOutputParser` | Parses model text into an instance of a Pydantic model. | Using a prompt/model chain where the model returns text. | Produces a typed object and gives the prompt format instructions. | Text formatting can fail, so catch parse/validation errors. |
| `JsonOutputParser` | Parses JSON text into standard Python dict/list values. | You need JSON-shaped data without immediately requiring a typed object. | Simple and flexible; supports JSON output parsing. | Parsing JSON alone does not enforce the application's schema or constraints. |
| Native structured output | A model's `with_structured_output(Model)` interface requests and parses schema-shaped output. | The provider/model supports structured output and you want less text-format prompt plumbing. | Often more reliable than "JSON please"; can return a typed model. | Provider support and method details vary; validate and handle failures. |
| Agent `response_format` | `create_agent(..., response_format=Schema)` selects structured output; `ToolStrategy` and `ProviderStrategy` explicitly select a method. | An agent needs both tool use and a structured final result. | Automatic strategy selection is convenient; explicit strategies provide control. | Provider support varies; validate the result and handle failures. |
| Validation errors and retries | Invalid values raise errors; the application can report, retry once, or stop safely. | Invalid output is recoverable and a bounded retry is safe. | Prevents malformed data silently reaching business logic. | Retries cost time/tokens and can repeat side effects; bound and inspect them. |

## Exercise

[`output_parsers.py`](./output_parsers.py) is executable and runs all examples
in sequence: model-to-parser chains using Pydantic and JSON parsers, native
structured output using Pydantic and JSON Schema, validation, and a comparison
of native JSON output with function-call output.

```bash
python topics/03_output_parsers/output_parsers.py
```

The script uses the provider/model in `.env`; pass `--provider` or `--model` to
override them. It makes six model calls, so ensure the configured model is
available before running.

## Strategy comparison

The script compares the model-level approaches against the same support ticket
and `SupportDecision` schema:

```python
ticket = (
    "A password-reset email is not arriving; billing is unaffected. "
    "Classify this as account, mark it urgent because a payment is due "
    "today, and recommend resending the reset email."
)

# Provider-native JSON Schema
native_result = model.with_structured_output(
    SupportDecision, method="json_schema"
).invoke(ticket)

# Tool/function-calling approach
tool_result = model.with_structured_output(
    SupportDecision, method="function_calling"
).invoke(ticket)
```

`json_schema` asks a supported provider to constrain output to the schema.
`function_calling` asks the model to return the schema as a tool call. The
current OpenAI, Google GenAI, and Ollama integrations expose both methods used
here, but behavior depends on the selected model. Pydantic validates each
parsed result locally.

For an agent, LangChain v1 exposes the strategies through `response_format`:

```python
from langchain.agents import create_agent
from langchain.agents.structured_output import ProviderStrategy, ToolStrategy

# Choose one explicitly, or pass SupportDecision for automatic selection.
response_format = ProviderStrategy(SupportDecision)
# response_format = ToolStrategy(SupportDecision)
agent = create_agent(model, tools, response_format=response_format)
result = agent.invoke({"messages": [{"role": "user", "content": ticket}]})
```

Usually pass `response_format=SupportDecision` and let v1 choose based on model
capabilities. Both strategies return the value under
`result["structured_response"]`.
