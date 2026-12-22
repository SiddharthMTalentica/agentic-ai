# AI Training Course

## Topics

- [01 — Prompt Templates](./topics/01_prompt/README.md)
- [02 — Agent Fundamentals](./topics/02_agent_fundamentals/README.md)
- [03 — Output Parsers](./topics/03_output_parsers/README.md)
- [04 — Agents and Tools](./topics/04_agents_and_tools/README.md)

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

If `.env` does not exist yet, copy the example and set the provider and model:

```bash
cp .env.example .env
```

For Ollama, use `MODEL_PROVIDER=ollama` and `MODEL_NAME=llama3.2`. For OpenAI, use `MODEL_PROVIDER=openai`, set `OPENAI_API_KEY`, and choose a model such as `gpt-4o-mini`. For Gemini, use `MODEL_PROVIDER=google_genai`, set `GOOGLE_API_KEY`, and choose a model such as `gemini-2.5-flash`.

Keep `.env` private; it is excluded from Git. Run the shared caller or a topic exercise after activating `.venv`:

```bash
python llm_call.py "Explain prompt templates in one sentence."
python topics/01_prompt/prompt_templates_exercise.py
```
