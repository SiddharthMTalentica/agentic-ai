# AI Training Course

## Topics

- [01 — Prompt Templates](./topics/01_prompt/README.md)
- [02 — Agent Fundamentals](./topics/02_agent_fundamentals/README.md)
- [03 — Output Parsers](./topics/03_output_parsers/README.md)
- [04 — Agents and Tools](./topics/04_agents_and_tools/README.md)
- [05 — Advanced Agents and Tools](./topics/05_advanced_agents_and_tools/README.md)
- [06 — LCEL](./topics/06_lcel/README.md)
- [07 — LangGraph](./topics/07_langgraph/README.md)
- [08 — Multi-Agent Systems](./topics/08_multi_agent/README.md)

The graph for topic 07 is drawn in
[its overview](./topics/07_langgraph/overview.md).

## Virtual environment

Use Python 3.12 or newer. Create and activate the project environment with
[`uv`](https://docs.astral.sh/uv/), then install dependencies:

```bash
uv venv --python 3.12 --seed .venv
source .venv/bin/activate
uv pip install --python .venv/bin/python -r requirements.txt
```

## Shared LLM caller

[`llm_call.py`](./llm_call.py) provides `build_chat_model` for configured LangChain model instances and `call_llm` for text-only calls. Both use the provider, model, temperature, and API keys from `.env`.

The project `.env` takes precedence over inherited shell variables, preventing
stale terminal settings from selecting a different provider. Topic CLI flags
such as `--provider` and `--model` can still override it.

If `.env` does not exist yet, copy the example and set the provider and model:

```bash
cp .env.example .env
```

For Groq, use `MODEL_PROVIDER=groq`, set `GROQ_API_KEY`, and choose a supported model such as `openai/gpt-oss-20b`. Ollama uses `MODEL_PROVIDER=ollama` and `MODEL_NAME=llama3.2`. OpenAI uses `MODEL_PROVIDER=openai` and `OPENAI_API_KEY`; Gemini uses `MODEL_PROVIDER=google_genai` and `GOOGLE_API_KEY`.

The Topic 05 model-recovery demo also uses `FALLBACK_MODEL_PROVIDER` and
`FALLBACK_MODEL` to configure its backup model independently of the primary.

Keep `.env` private; it is excluded from Git. Run the shared caller or a topic exercise after activating `.venv`:

```bash
python llm_call.py "Explain prompt templates in one sentence."
python topics/01_prompt/prompt_templates_exercise.py
```
