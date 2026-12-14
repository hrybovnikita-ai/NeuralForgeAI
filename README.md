# NeuralForge AI

## Run locally

Open a terminal in the `NeuralForgeAI` project folder and start the API
using the project's virtual environment:

```powershell
.\.venv\Scripts\python.exe backend\main.py
```

In Git Bash, the equivalent command is:

```bash
./.venv/Scripts/python.exe backend/main.py
```

Keep that terminal running. In a second terminal, start the frontend:

```bash
cd frontend
npm run dev
```

Open the URL printed by Vite (normally http://localhost:5173).
The API health endpoint is http://127.0.0.1:8000/api/health.

If you already activated the project virtual environment, you can also run
`python main.py` from the `ai_engine` directory; its launcher starts the same API.

The frontend forwards `/api` requests to port 8000. If the dashboard reports
HTTP 502 or "API offline", check that the backend terminal is still running
and inspect its error output. Starting only the frontend does not start the API.
