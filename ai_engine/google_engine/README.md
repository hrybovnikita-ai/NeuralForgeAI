# Gemini text generation

The Gemini client uses the official `google-genai` SDK. Configure
`GOOGLE_API_KEY` in the ignored project `.env` file or the process environment.
`OPENAI_API_KEY` is optional; the local SFT model requires no provider key.

The FastAPI API supports provider selection per request:

- `GET /api/ai/providers` reports which providers are configured.
- `GET /api/ai/providers/{provider}/models` discovers available models.
- `POST /api/ai/generate` generates text and returns provider token usage.
- `POST /api/ai/stream` streams text/usage events as server-sent events.
- `GET /api/ai/usage` reports in-memory totals for the running API process.

Use `provider` values `gemini`, `openai`, or `local` in generation requests.
Gemini/OpenAI emit incremental text deltas. Local generation streams snapshots
of the text produced so far, allowing token-decoder revisions without losing
characters. Usage arrives as a final event. Provider errors return sanitized
messages; credentials and provider response bodies are never exposed.

Run the offline coverage with:

```powershell
.venv/Scripts/python.exe -m pytest ai_engine/google_engine/test_google.py ai_engine/openai_engine/test_openai.py tests/test_provider_api.py -q
```

The integration does not start or alter model training and does not change the
existing training dependency versions.
