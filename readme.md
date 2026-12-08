# Business Text Classifier API

A Python and FastAPI demo that uses Ollama to turn support messages and other business text into structured categories, confidence labels, and suggested actions. It includes a browser UI, HTTP endpoints for single and batch classification, and an in-memory history and statistics view.

## Run locally

Install Python and Ollama. Run these commands from the repository root on Windows. On macOS or Linux, use `.venv/bin/python` and `cp .env.example .env`.

```powershell
ollama pull qwen2.5:7b
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
Copy-Item .env.example .env
.venv\Scripts\python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000> or use the interactive API docs at `/docs`. For a sample classification, try “The parcel arrived with a broken screen. I would like a replacement.”

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `POST` | `/classify` | Classify one message |
| `POST` | `/classify/batch` | Classify up to ten messages |
| `GET` | `/stats` | Return category totals for the current process |
| `GET` | `/history` | Return recent classifications for the current process |
| `GET` | `/health` | Show the API status and configured model |

The API validates input and normalizes the model response to its response schema. Confidence values are model-generated labels. The local demo keeps recent input text in process memory, so use fictional examples when demonstrating it.

## Author

Wong Xing Han
