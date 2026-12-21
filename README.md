# AI Training Course

## Topics

- [01 — Prompt Templates](./topics/01_prompt/README.md)
- [02 — Agent Fundamentals](./topics/02_agent_fundamentals/README.md)

## Virtual environment

Create and activate the project environment, then install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

This environment uses Python 3.9.6; the Google SDK warns that Python 3.9 is end-of-life. Use Python 3.11+ for a fresh environment when available.

## Shared LLM caller

[`llm_call.py`](./llm_call.py) is a reusable LangChain model call for course topics. It reads the default provider, model name, temperature, and API keys from `.env`.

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
