# Prompt Templates

## What this topic is

Prompting is how you give an AI task instructions and input. Templates make prompts reusable; chat prompts separate system instructions from the user's message.

## Patterns compared

| Pattern | What it is | Use it when | Main trade-off |
| --- | --- | --- | --- |
| Zero-shot | Give instructions without examples. | The task is simple or instructions are clear. | The model may interpret the desired style differently. |
| Role prompt | Set behavior or expertise in a system message. | Tone, scope, or rules should stay consistent. | A role alone may not explain the exact output you want. |
| Few-shot | Include example inputs and outputs. | You need a specific style, format, or decision pattern. | Examples use more tokens and can bias responses. |
| Chain-of-Thought (optional) | Encourage the model to reason through a task before answering. | The task needs multiple reasoning steps. | Can add latency and verbosity; this exercise requests only a brief rationale. |

## Main takeaway

Use clear instructions first. Add examples when they improve consistency. Keep stable rules in the system message and changing input in the human message.

## Concepts

- **PromptTemplate:** reusable text with input variables. Partial variables fill in stable context, constraints, or output instructions.
- **Chat messages:** system messages hold rules, human messages hold the request, and AI messages can demonstrate examples.
- **Few-shot:** examples can clarify the expected pattern, but add tokens and may bias the answer.
- **Chain-of-Thought:** encourages careful reasoning; this exercise shows only the final answer and a brief rationale.
- **Prompt structure:** include context, constraints, and the required output format.

## Exercise

[`prompt_templates_exercise.py`](./prompt_templates_exercise.py) has separate functions for zero-shot, role, few-shot, and Chain-of-Thought prompts. It compares the first three; use `--include-cot` to run Chain-of-Thought separately. Use `--show-prompts` to inspect system, human, and AI messages as role/content dictionaries.

Model JSON responses are pretty-printed; missing keys or text outside the JSON object are noted.

ReAct is another technique mentioned for a later course topic; it is not part of this exercise.

Run it from the project root after activating `.venv`:

```bash
python topics/01_prompt/prompt_templates_exercise.py
```

The exercise uses `MODEL_PROVIDER` and `MODEL_NAME` from the project `.env` file. Ollama must be running locally, or set the appropriate hosted provider and API key in `.env`.
