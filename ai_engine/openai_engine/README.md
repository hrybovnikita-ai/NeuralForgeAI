# NeuralForgeAI OpenAI provider

The remote client lives here, independently of local LLM training. Existing
AllModelAI helpers remain in AllModelAI. OpenAI is an optional remote provider;
Gemini and the locally trained LLM are available through the same NeuralForge
API.

From the NeuralForgeAI directory:

```powershell
.venv/Scripts/python.exe -m ai_engine.openai_engine.client
.venv/Scripts/python.exe -m pytest ai_engine/openai_engine/test_openai.py -q
.venv/Scripts/python.exe -m pyright --project pyrightconfig.json
```

The connection command makes a read-only models-list request. Success is printed
only after the request completes; errors omit credentials and response bodies.
The client also supports text generation and streamed responses.

Configuration uses `OPENAI_API_KEY` from the process environment first, then
`NeuralForgeAI/.env`, regardless of working directory. Importing configuration
does not mutate process environment or make requests. Existing `.env` values are
preserved; `.env.example` contains no credentials. The local `.env` is Git-ignored.
The client uses the official `https://api.openai.com/v1` endpoint, a 30-second
timeout and two retries. The FastAPI endpoints under `/api/ai` provide model
discovery, provider selection, generation, streaming and per-process token
totals. SDK usage follows the
[OpenAI Python SDK documentation](https://github.com/openai/openai-python).

Runtime dependencies are declared in the project `requirements.txt`; the
development type checker is in `requirements-dev.txt`. Do not reinstall the
entire training environment merely to run the connection command.

Open `NeuralForgeAI.code-workspace` in VS Code/Cursor so Pylance sees the project
root and its `.venv`. If the editor previously selected another interpreter,
run **Python: Select Interpreter** and select
`NeuralForgeAI/.venv/Scripts/python.exe`. Run the client as the module shown above,
not as a standalone file. No global editor settings or AllModelAI interpreter
settings were changed. The Pyright configuration checks this integration; it
does not claim to type-check the entire existing ML project.

Offline tests cover model discovery, generation, streaming and sanitized errors.
No model or dataset files are modified by this integration.
