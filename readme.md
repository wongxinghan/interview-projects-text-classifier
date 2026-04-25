# Business Text Classifier API

> A B2B REST API that classifies business text into structured categories using local LLM inference. No customer data leaves the network. Built with FastAPI + Ollama.

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Ollama](https://img.shields.io/badge/Ollama-local%20LLM-black)](https://ollama.com/)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

---

## Why This Exists

Enterprise systems — CRMs, helpdesks, complaint trackers, mailbox routers — generate large volumes of unstructured text that humans manually triage every day. This API acts as a thin AI middleware: any business system can POST a piece of text and receive a structured classification it can route automatically, without needing any AI knowledge on the client side.

Every classification runs locally via Ollama, which means:

- **No customer data leaves the network** — critical for regulated sectors like banking and healthcare.
- **No per-token API costs** — predictable cost at any volume.
- **Full control over the model** — swap models via a single environment variable.

---

## Demo

The API ships with a single-page demo UI at `/`. Paste any business text, optionally add context, and see a colour-coded classification in seconds. A live stats panel polls `/stats` every 5 seconds for management-level visibility.

> *Add screenshots of the demo UI and Swagger docs here once captured.*

---

## Tech Stack

| Layer | Technology |
|---|---|
| API Framework | FastAPI (Python 3.10+) |
| Validation | Pydantic v2 |
| LLM Inference | Ollama (local, model-agnostic) |
| Frontend | Vanilla HTML / CSS / JavaScript (single file, no framework) |
| Storage | In-memory (history + stats; resets on restart) |
| Server | Uvicorn |

**Default model:** `qwen2.5:7b` — selected for its strong structured-JSON output reliability. Fully configurable via `.env`; the API works with `llama3`, `mistral`, `phi3`, or any model Ollama supports.

---

## Architecture

```mermaid
flowchart LR
    Client[B2B Client] -->|POST /classify| API[FastAPI]
    API --> Validate{Validate Input}
    Validate -->|invalid| Reject[400 Error]
    Validate -->|valid| Prompt[Build Strict-JSON Prompt]
    Prompt --> Ollama[Ollama Local LLM]
    Ollama --> Parse[Parse JSON Response]
    Parse --> Normalize[Normalize to Pydantic Schema]
    Normalize --> History[Record to In-Memory History]
    History --> Response[Return Structured JSON]
    Response --> Client
```

The pipeline is stateless on the request side. The only persistent state is an in-memory history list which feeds the `/history` and `/stats` endpoints. For production, this would be moved to Redis or a time-series database.

---

## Features

- **Single classification** via `POST /classify` — structured JSON in 1-3 seconds after the model is warm.
- **Batch processing** via `POST /classify/batch` — up to 10 texts per request, pre-validated to avoid wasted LLM calls.
- **In-memory audit log** — last 20 classifications retrievable via `GET /history`, complete with UTC timestamps.
- **Live category stats** via `GET /stats` — full breakdown including zero-count categories so the schema is always complete.
- **Demo UI** at `/` — single-page interface with colour-coded category badges and a 5-second auto-refreshing stats panel.
- **Auto-generated Swagger docs** at `/docs` — grouped by tag (Classification, Analytics, System).
- **CORS enabled** — any third-party origin can integrate.
- **Two-layer validation** — frontend mirrors backend rules for instant UX feedback.

---

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Demo UI (single-page web app) |
| `GET` | `/health` | Health check + model info |
| `POST` | `/classify` | Classify a single piece of text |
| `POST` | `/classify/batch` | Classify up to 10 texts in one request |
| `GET` | `/history` | Last 20 classifications, newest first |
| `GET` | `/stats` | Aggregate category breakdown |
| `GET` | `/docs` | Auto-generated Swagger documentation |

### Example: Single Classification

**Request**

```http
POST /classify HTTP/1.1
Content-Type: application/json

{
  "text": "Your delivery arrived 3 days late and the box was damaged.",
  "context": "e-commerce"
}
```

**Response**

```json
{
  "category": "COMPLAINT",
  "confidence": "High",
  "reasoning": "The text expresses dissatisfaction with the delivery service, mentioning lateness and damage to the package.",
  "suggested_action": "Respond to the customer promptly to address their concerns and offer a solution or compensation."
}
```

### Example: Batch Classification

**Request**

```http
POST /classify/batch HTTP/1.1
Content-Type: application/json

{
  "items": [
    {"text": "What are your business hours during public holidays?", "context": ""},
    {"text": "I love the new dashboard, the analytics tab is fantastic!", "context": "SaaS"},
    {"text": "URGENT: production database is offline!", "context": "infrastructure"}
  ]
}
```

**Response**

```json
{
  "total": 3,
  "results": [
    {"category": "INQUIRY", "confidence": "High", "reasoning": "...", "suggested_action": "..."},
    {"category": "FEEDBACK", "confidence": "High", "reasoning": "...", "suggested_action": "..."},
    {"category": "URGENT",  "confidence": "High", "reasoning": "...", "suggested_action": "..."}
  ]
}
```

### Categories

| Category | Use Case |
|---|---|
| `COMPLAINT` | Negative sentiment about a product or service |
| `INQUIRY` | Questions, information requests |
| `FEEDBACK` | Suggestions, positive sentiment, feature requests |
| `URGENT` | Time-sensitive issues requiring immediate action |
| `SPAM` | Promotional, automated, or irrelevant content |
| `OTHER` | Anything that does not fit the categories above |

---

## Quick Start (Windows)

### Prerequisites

- Python 3.10 or later
- [Ollama](https://ollama.com/) installed and running locally
- A pulled model (e.g. `ollama pull qwen2.5:7b`)

### Installation

```cmd
git clone https://github.com/yourusername/text-classifier.git
cd text-classifier
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### Configuration

Create a `.env` file in the project root:

```env
OLLAMA_URL=http://localhost:11434/api/generate
OLLAMA_MODEL=qwen2.5:7b
OLLAMA_FALLBACK_MODEL=qwen2.5:7b
```

### Run the Server

```cmd
uvicorn main:app --reload
```

Then open:

- **Demo UI:** http://localhost:8000/
- **Swagger docs:** http://localhost:8000/docs
- **Health check:** http://localhost:8000/health

The first classification call takes 15-30 seconds while Ollama loads the model into memory. Subsequent calls drop to 1-3 seconds.

---

## Project Structure

```
text-classifier/
├── main.py                 # FastAPI app, routes, models, helpers
├── requirements.txt        # Python dependencies
├── .env                    # Ollama configuration (not committed)
├── .gitignore
├── README.md
└── static/
    └── index.html          # Demo UI (HTML + inline CSS + vanilla JS)
```

---

## Design Decisions

**1. Local LLM over cloud API.**
For B2B applications handling sensitive customer data, running inference locally eliminates data privacy concerns and per-token costs. Trade-off: slower per-request latency and a hardware floor for the model size.

**2. Strict-JSON prompting with two-layer validation.**
The prompt explicitly instructs the LLM to return JSON only — no markdown, no preamble. The Python code then validates the parsed result against a hard-coded category enum. If the LLM returns a malformed category, it is normalized to `OTHER` rather than crashing. This makes the API resilient to LLM output drift.

**3. Pre-validation in batch endpoint.**
The batch endpoint validates every item upfront *before* making any LLM calls. If item 7 of 10 is malformed, the whole batch fails fast in milliseconds rather than wasting 6 LLM calls (~30 seconds) before discovering the issue. This pattern matters at scale.

**4. In-memory storage for history and stats.**
Intentional simplification for a prototype. The data layer is a single Python list — easy to swap for Redis, PostgreSQL, or a time-series database when productionizing without changing the API surface.

**5. Pydantic models for everything.**
Every request and response is validated against a Pydantic schema. This gives free OpenAPI generation, automatic 422 validation errors with field-level details, and IDE autocomplete throughout the codebase.

**6. CORS enabled for `*` origins.**
For demo and B2B integration purposes. In production, this would be locked down to a specific allowlist of client domains.

---

## Future Improvements

- **Persistent storage** — replace in-memory history with Redis or PostgreSQL for durability and multi-instance support.
- **Authentication** — JWT or API-key middleware for per-client identity and rate limiting.
- **Feedback loop** — let clients flag misclassifications, store them, and use the data to refine the prompt or fine-tune a smaller model.
- **Async LLM calls in batch** — currently sequential to keep Ollama from being overwhelmed; with a GPU-hosted model and a queue, batch could be parallelized.
- **Containerization** — Dockerfile with multi-stage build for deployment behind a load balancer.
- **Observability** — structured logging, request tracing, and Prometheus metrics for category-rate alerting.

---

## License

MIT

---

## Author

**Wong Xing Han**
Bachelor of Information Technology (Hons), Software Systems Development
Tunku Abdul Rahman University of Management and Technology (TAR UMT)
Kuala Lumpur, Malaysia

Built as part of a technical interview project for [InnoQuest Technologies Sdn Bhd](https://innoquesttech.my).