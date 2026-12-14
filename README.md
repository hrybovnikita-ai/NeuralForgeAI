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

## Local inference on Windows

Install the dependencies from `requirements.txt` in the project environment.
The standard command above runs on CPU when that environment has CPU-only
PyTorch. For the local Python 3.11 setup with a matching CUDA PyTorch and
Torchvision pair already in `.venv-gpu`, use this API launch command instead
in a separate PowerShell session from the project root.

```powershell
$env:PYTHONPATH = (Resolve-Path .venv-gpu/Lib/site-packages).Path
$env:HF_HUB_OFFLINE = '1'
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
.\.venv\Scripts\python.exe backend\main.py
```

Offline mode requires the cached Qwen base weights for all three Qwen
variants. Keep CUDA packages together and first on the search path. Mixing
CPU PyTorch with a CUDA build of Torchvision can break Qwen imports.
Use one API worker so model ownership and GPU checks share a single runtime.

The inference dashboard shows generation errors and cancellations separately.
For older API clients, `/api/inference/runtime` retains `failed_requests` as
the sum of `error_requests` and `cancelled_requests`. A rejected preflight
does not enter the generation counters. Check the HTTP status and server
logs for rejected loads and requests.
