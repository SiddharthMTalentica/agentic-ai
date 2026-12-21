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
| Agent `response_format` (LangChain v1) | `create_agent(..., response_format=Schema)` selects structured output; `ToolStrategy` and `ProviderStrategy` explicitly select a method. | A LangChain v1 agent needs both tool use and a structured final result. | Automatic strategy selection is convenient; explicit strategies provide control. | This repo pins LangChain 0.3.x, so the v1 `create_agent` API isn't executable here. |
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

This project uses LangChain 0.3.x, so `ToolStrategy` and `ProviderStrategy`
aren't available as agent wrappers. The script runs their underlying model-level
approaches against the same support ticket and `SupportDecision` schema:

```python
ticket = (
    "A password-reset email is not arriving; billing is unaffected. "
    "Classify this as account, mark it urgent because a payment is due "
    "today, and recommend resending the reset email."
)

# Provider-native JSON Schema (Ollama and OpenAI integrations)
native_result = model.with_structured_output(
    SupportDecision, method="json_schema"
).invoke(ticket)

# Tool/function-calling approach
tool_result = model.with_structured_output(
    SupportDecision, method="function_calling"
).invoke(ticket)
```

`json_schema` asks a supported provider to constrain output to the schema.
`function_calling` asks the model to return the schema as a tool call. For
Google's integration this exercise uses `json_mode` instead of `json_schema`;
that ensures JSON mode but not strict schema enforcement, so Pydantic validates
the result locally.

In LangChain v1, the same choices are exposed to agents as:

```python
agent = create_agent(model, tools, response_format=ProviderStrategy(SupportDecision))
agent = create_agent(model, tools, response_format=ToolStrategy(SupportDecision))
```

Usually pass `response_format=SupportDecision` and let v1 choose based on model
capabilities. Both strategies return the value under
`result["structured_response"]`.

## Self-check

- **Why Pydantic instead of “JSON please”?** A prompt describes a preference;
  a Pydantic model defines required fields, types, descriptions, and constraints.
  It generates JSON Schema and validates the parsed result into a typed object.
  Valid JSON can still contain invalid values, and valid structure does not prove
  the answer is factually correct.
- **What happens when output is invalid?** `PydanticOutputParser` raises a
  parsing exception when the text cannot be parsed or validated; direct
  Pydantic validation raises `ValidationError`. Catch the specific error, then
  retry a limited number of times or fail clearly. Do not silently use invalid
  data. Retries add cost and may be unsafe when a model call triggers actions.
- **Parser or native structured output in v1?** Prefer native structured output
  when the model/provider supports it: it can constrain generation directly and
  avoids relying only on prompt instructions. Use a parser-backed chain when
  broader model compatibility or explicit text parsing is needed. Both still
  require error handling and validation.
- **`ToolStrategy` or `ProviderStrategy`?** With LangChain v1 agents,
  imagine classifying this support ticket: “I cannot reset my password and
  have a payment due today.” Define one Pydantic schema, `SupportDecision`,
  containing `category`, `priority`, and `next_step`. Use that same schema with
  either strategy:

  ```python
  # Provider supports native schema-constrained output.
  agent = create_agent(model, tools, response_format=ProviderStrategy(SupportDecision))

  # Or: model supports tool calls, but not native schema output.
  agent = create_agent(model, tools, response_format=ToolStrategy(SupportDecision))

  ticket = "I cannot reset my password and have a payment due today."
  result = agent.invoke({
      "messages": [{"role": "user", "content": ticket}]
  })
  decision = result["structured_response"]
  ```

  The strategy changes how the model is asked for the result, not the schema or
  ticket. `ProviderStrategy` uses the provider's native structured-output
  feature; `ToolStrategy` represents the result as a tool call (not an
  application action). Usually prefer automatic selection with
  `response_format=SupportDecision`. The script prints this as a v1 reference
  example because the project currently uses LangChain 0.3.x.
