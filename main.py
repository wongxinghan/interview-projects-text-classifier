"""
Business Text Classifier API - Phase 3
A B2B REST API that classifies business text into categories using a local LLM (Ollama).
Adds: demo UI served at /, CORS middleware, Swagger metadata polish.
"""

import json
import os
import re
from datetime import datetime, timezone
from typing import List

import requests
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

# Load environment variables from .env file
load_dotenv()

# Ollama configuration (configurable via .env)
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3")
OLLAMA_FALLBACK_MODEL = os.getenv("OLLAMA_FALLBACK_MODEL", "mistral")

# Valid classification values used to normalise LLM output
VALID_CATEGORIES = ["COMPLAINT", "INQUIRY", "FEEDBACK", "URGENT", "SPAM", "OTHER"]
VALID_CONFIDENCE = ["High", "Medium", "Low"]

# In-memory storage for classification history (resets on server restart)
classification_history: List[dict] = []

# Initialise FastAPI app with metadata for Swagger auto-docs
app = FastAPI(
    title="Business Text Classifier API",
    description=(
        "AI-powered REST API for classifying business text using local LLM inference via Ollama. "
        "Designed for B2B integration: send any customer feedback, support ticket, or email "
        "and receive a structured JSON classification with category, confidence, reasoning, and a suggested action."
    ),
    version="1.0.0",
    contact={"name": "Wong Xing Han", "url": "https://github.com/"},
)

# Enable CORS so any B2B client (different origin) can call the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount the static directory for serving the demo UI
app.mount("/static", StaticFiles(directory="static"), name="static")


# ---------- Pydantic Models ----------

class ClassifyRequest(BaseModel):
    """Input schema - a single piece of business text plus optional context."""
    text: str = Field(..., description="The business text to classify")
    context: str = Field(default="", description="Optional business context (e.g. 'e-commerce')")


class ClassifyResponse(BaseModel):
    """Output schema - the structured classification result."""
    category: str = Field(..., description="One of: COMPLAINT, INQUIRY, FEEDBACK, URGENT, SPAM, OTHER")
    confidence: str = Field(..., description="High, Medium, or Low")
    reasoning: str = Field(..., description="One-sentence reason for the classification")
    suggested_action: str = Field(..., description="Recommended action for the business team")


class BatchClassifyRequest(BaseModel):
    """Input schema for batch classification - accepts up to 10 items."""
    items: List[ClassifyRequest] = Field(..., description="List of up to 10 classification requests")


class BatchClassifyResponse(BaseModel):
    """Output schema for batch classification - count plus list of results."""
    total: int = Field(..., description="Number of items classified in this batch")
    results: List[ClassifyResponse] = Field(..., description="Classification result per input item")


class HistoryEntry(BaseModel):
    """A single record in the in-memory classification history."""
    timestamp: str = Field(..., description="UTC ISO timestamp of when the classification was made")
    input_text: str = Field(..., description="First 100 characters of the original input")
    result: ClassifyResponse = Field(..., description="The classification result returned to the caller")


class HistoryResponse(BaseModel):
    """Output schema for the /history endpoint."""
    total_processed: int = Field(..., description="Total number of classifications since server start")
    recent: List[HistoryEntry] = Field(..., description="Up to the last 20 classification records, newest first")


class StatsResponse(BaseModel):
    """Output schema for the /stats endpoint."""
    total_classified: int = Field(..., description="Total number of classifications since server start")
    category_breakdown: dict = Field(..., description="Count of how many times each category appeared")


# ---------- Helper Functions ----------

def build_classification_prompt(text: str, context: str) -> str:
    """Builds the strict-JSON classification prompt sent to the LLM."""
    return (
        "You are a business text classifier. Classify the following text into EXACTLY "
        "ONE of these categories: COMPLAINT, INQUIRY, FEEDBACK, URGENT, SPAM, OTHER.\n"
        "Also provide: confidence level (High/Medium/Low), one sentence of reasoning, "
        "and a suggested action for a business team to take.\n\n"
        "Respond ONLY with a valid JSON object in this EXACT format. "
        "Do NOT include markdown, code fences, or any extra text:\n"
        '{"category": "...", "confidence": "...", "reasoning": "...", "suggested_action": "..."}\n\n'
        f"Text to classify: {text}\n"
        f"Business context (if any): {context}\n\n"
        "JSON response:"
    )


def call_ollama(prompt: str, model: str = None) -> str:
    """Sends a prompt to the local Ollama server and returns the raw text response."""
    if model is None:
        model = OLLAMA_MODEL
    try:
        response = requests.post(
            OLLAMA_URL,
            json={"model": model, "prompt": prompt, "stream": False},
            timeout=120,
        )
        response.raise_for_status()
        return response.json().get("response", "")
    except requests.exceptions.ConnectionError:
        raise HTTPException(
            status_code=503,
            detail="Cannot connect to Ollama. Ensure it is running on localhost:11434.",
        )
    except requests.exceptions.Timeout:
        raise HTTPException(
            status_code=504,
            detail="Ollama request timed out. The model may still be loading.",
        )
    except requests.exceptions.HTTPError as e:
        if model == OLLAMA_MODEL and model != OLLAMA_FALLBACK_MODEL:
            try:
                return call_ollama(prompt, model=OLLAMA_FALLBACK_MODEL)
            except HTTPException:
                pass
        raise HTTPException(status_code=502, detail=f"Ollama error: {str(e)}")


def parse_classification_json(raw_text: str) -> dict:
    """Extracts a JSON object from the LLM's raw output, even if surrounded by other text."""
    try:
        return json.loads(raw_text.strip())
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", raw_text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass

    raise ValueError("Could not parse JSON from LLM response")


def normalize_classification(parsed: dict) -> ClassifyResponse:
    """Validates and normalises the parsed LLM output into a ClassifyResponse."""
    category = str(parsed.get("category", "OTHER")).upper().strip()
    if category not in VALID_CATEGORIES:
        category = "OTHER"

    confidence = str(parsed.get("confidence", "Low")).strip().capitalize()
    if confidence not in VALID_CONFIDENCE:
        confidence = "Low"

    reasoning = str(parsed.get("reasoning", "No reasoning provided.")).strip()
    suggested_action = str(parsed.get("suggested_action", "Review manually.")).strip()

    return ClassifyResponse(
        category=category,
        confidence=confidence,
        reasoning=reasoning,
        suggested_action=suggested_action,
    )


def _validate_text_field(text: str) -> str:
    """Validates a single input text - strips, checks empty, checks min length."""
    text_clean = text.strip()
    if not text_clean:
        raise HTTPException(status_code=400, detail="Field 'text' cannot be empty.")
    if len(text_clean) < 10:
        raise HTTPException(
            status_code=400,
            detail="Field 'text' must be at least 10 characters long.",
        )
    return text_clean


def _classify_one(request: ClassifyRequest) -> ClassifyResponse:
    """Core classification pipeline - validate, prompt, call LLM, parse, normalise."""
    text_clean = _validate_text_field(request.text)
    prompt = build_classification_prompt(text_clean, request.context)
    raw_response = call_ollama(prompt)

    try:
        parsed = parse_classification_json(raw_response)
    except ValueError:
        raise HTTPException(
            status_code=502,
            detail="LLM did not return valid JSON. Try again or rephrase the input.",
        )

    return normalize_classification(parsed)


def _record_history(input_text: str, result: ClassifyResponse) -> None:
    """Appends a single classification record to the in-memory history list."""
    classification_history.append({
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "input_text": input_text[:100],
        "result": result.model_dump(),
    })


# ---------- API Endpoints ----------

@app.get("/", include_in_schema=False)
def serve_demo_ui():
    """Serves the single-page demo UI at the root path."""
    return FileResponse("static/index.html")


@app.get("/health", tags=["System"])
def health_check():
    """Health check - confirms the API is alive and reports the configured model."""
    return {"status": "ok", "model": OLLAMA_MODEL}


@app.post("/classify", response_model=ClassifyResponse, tags=["Classification"])
def classify_text(request: ClassifyRequest):
    """
    Classify a single piece of business text into one of six categories.

    Returns category, confidence level, reasoning, and a suggested action.
    Rejects empty input or text shorter than 10 characters.
    """
    result = _classify_one(request)
    _record_history(request.text.strip(), result)
    return result


@app.post("/classify/batch", response_model=BatchClassifyResponse, tags=["Classification"])
def classify_batch(request: BatchClassifyRequest):
    """
    Classify up to 10 pieces of business text in a single request.

    Each item is processed sequentially through the same pipeline as /classify.
    All items are validated upfront so a malformed item does not waste LLM calls.
    """
    if not request.items:
        raise HTTPException(status_code=400, detail="Batch must contain at least 1 item.")
    if len(request.items) > 10:
        raise HTTPException(status_code=400, detail="Batch cannot exceed 10 items.")

    for idx, item in enumerate(request.items):
        try:
            _validate_text_field(item.text)
        except HTTPException as e:
            raise HTTPException(
                status_code=400,
                detail=f"Item {idx}: {e.detail}",
            )

    results: List[ClassifyResponse] = []
    for item in request.items:
        result = _classify_one(item)
        _record_history(item.text.strip(), result)
        results.append(result)

    return BatchClassifyResponse(total=len(results), results=results)


@app.get("/history", response_model=HistoryResponse, tags=["Analytics"])
def get_history():
    """
    Return the 20 most recent classification records (newest first).

    History is kept in-memory and resets when the server restarts.
    """
    recent = list(reversed(classification_history[-20:]))
    return {
        "total_processed": len(classification_history),
        "recent": recent,
    }


@app.get("/stats", response_model=StatsResponse, tags=["Analytics"])
def get_stats():
    """
    Return aggregate statistics - total classifications and per-category counts.

    Categories with zero hits are still shown so the schema is always complete.
    """
    breakdown = {cat: 0 for cat in VALID_CATEGORIES}
    for entry in classification_history:
        category = entry["result"].get("category")
        if category in breakdown:
            breakdown[category] += 1

    return StatsResponse(
        total_classified=len(classification_history),
        category_breakdown=breakdown,
    )