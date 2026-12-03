import asyncio
import base64
import io
import os
import secrets
import threading
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any

import pandas as pd
import psutil
import uvicorn
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, Field

from vigilis.classifier import LogClassifier
from vigilis.utils.config import load_yaml_config
from vigilis.utils.logger import logging

_APP_DIR: Path = Path(__file__).resolve().parent
_PARAMS: dict[str, Any] = load_yaml_config("params.yml")
_APP_CFG: dict[str, Any] = _PARAMS.get("app", {})
_BERT_CFG: dict[str, Any] = _PARAMS.get("bert", {})
_LLM_CFG: dict[str, Any] = _PARAMS.get("llm", {})
MAX_CSV_BYTES: int = int(_APP_CFG.get("max_csv_bytes", 10 * 1024 * 1024))  # 10 MB
_MAX_CSV_MB: str = f"{MAX_CSV_BYTES / (1024 * 1024):g}"
_TIER_2_MODEL: str = str(_BERT_CFG.get("model_name", "all-MiniLM-L6-v2"))
_TIER_3_MODEL: str = str(_LLM_CFG.get("model", "gemini-4-hydrogen"))
_READ_CHUNK_BYTES: int = 64 * 1024


def _compute_asset_version() -> str:
    mtimes = [
        int(p.stat().st_mtime)
        for p in (_APP_DIR / "static/css/style.css", _APP_DIR / "static/js/app.js")
        if p.exists()
    ]
    return str(max(mtimes)) if mtimes else "1"


_ASSET_VERSION: str = _compute_asset_version()
_FORMULA_PREFIXES: tuple[str, ...] = ("=", "+", "-", "@", "\t", "\r")


def _sanitize_csv_cell(value: Any) -> Any:
    """Neutralize spreadsheet formula prefixes on exported CSV string cells."""
    if isinstance(value, str) and value.lstrip().startswith(_FORMULA_PREFIXES):
        return f"'{value}"
    return value


class _LazyClassifier:
    """Lazily initializes LogClassifier once while keeping module import lightweight."""

    def __init__(self) -> None:
        self._instance: LogClassifier | None = None
        self._lock = threading.Lock()

    def load(self) -> LogClassifier:
        if self._instance is None:
            with self._lock:
                if self._instance is None:
                    self._instance = LogClassifier()
        return self._instance

    def classify_message(self, src: str, message: str) -> str:
        return self.load().classify_message(src, message)

    def batch_classify(self, logs: list[dict[str, str]]) -> list[str]:
        return self.load().batch_classify(logs)


# Initialize the classifier proxy globally; lifespan pre-warms it on app startup.
classifier: _LazyClassifier = _LazyClassifier()


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    await asyncio.to_thread(classifier.load)
    yield


# Initialize the FastAPI app with metadata
app = FastAPI(
    title="Vigilis Log Classifier",
    description="API and UI for classifying log messages using Regex, BERT, and LLM.",
    version="1.0.0",
    lifespan=lifespan,
)

# Mount static files directory to serve CSS and other static assets
app.mount("/static", StaticFiles(directory=str(_APP_DIR / "static")), name="static")

# Initialize Jinja2 templates for serving HTML pages
templates = Jinja2Templates(directory=str(_APP_DIR / "templates"))

# --- Prometheus Metrics Configuration ---
registry: CollectorRegistry = CollectorRegistry()

REQUEST_COUNT: Counter = Counter(
    "app_request_count",
    "Total number of requests to the app",
    ["method", "endpoint"],
    registry=registry,
)

REQUEST_LATENCY: Histogram = Histogram(
    "app_request_latency_seconds",
    "Latency of requests in seconds",
    ["endpoint"],
    registry=registry,
)

PREDICTION_COUNT: Counter = Counter(
    "model_prediction_count",
    "Count of predictions for each class",
    ["prediction"],
    registry=registry,
)

INPUT_LENGTH: Histogram = Histogram(
    "app_input_length_chars",
    "Length of input text in characters",
    buckets=[0, 50, 100, 200, 500, 1000, 2000, 5000, float("inf")],
    registry=registry,
)

ERROR_COUNT: Counter = Counter(
    "app_error_count",
    "Total number of errors",
    ["type"],
    registry=registry,
)

MEMORY_USAGE: Gauge = Gauge(
    "app_memory_usage_bytes",
    "Memory usage of the application in bytes",
    registry=registry,
)


def update_system_metrics() -> None:
    """
    Updates the system metrics gauge (memory usage) with the current process RSS.
    """
    process = psutil.Process(os.getpid())
    memory_info = process.memory_info()
    MEMORY_USAGE.set(memory_info.rss)


# --- Pydantic Models ---


class LogRequest(BaseModel):
    """
    Request schema for classifying a single log message.
    """

    source: str = Field(..., min_length=1, max_length=256)
    log_message: str = Field(..., min_length=1, max_length=100_000)


class LogResponse(BaseModel):
    """
    Response schema for a classification result.
    """

    source: str
    log_message: str
    label: str


class BatchLogRequest(BaseModel):
    """
    Request schema for classifying multiple log messages in a batch.
    """

    logs: list[LogRequest] = Field(..., max_length=1000)


class BatchLogResponse(BaseModel):
    """
    Response schema for batch classification results.
    """

    results: list[LogResponse]


# --- Web UI Endpoints ---


def _render_ui(request: Request, context: dict[str, Any]) -> Response:
    """Render index.html with a per-request CSP nonce and strict security headers."""
    csp_nonce = secrets.token_urlsafe(16)
    response: Response = templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            **context,
            "csp_nonce": csp_nonce,
            "asset_version": _ASSET_VERSION,
            "max_csv_mb": _MAX_CSV_MB,
            "tier_2_model": _TIER_2_MODEL,
            "tier_3_model": _TIER_3_MODEL,
        },
    )
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; "
        f"script-src 'self' 'nonce-{csp_nonce}'; "
        "style-src 'self' https://fonts.googleapis.com; "
        "font-src 'self' https://fonts.gstatic.com; "
        "img-src 'self' data:; "
        "connect-src 'self'; "
        "object-src 'none'; "
        "frame-ancestors 'none'; "
        "base-uri 'self'; "
        "form-action 'self'"
    )
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


def _build_summary(labels: list[str]) -> dict[str, int]:
    """Aggregate classification counts for the Frosty Dots summary metric cards."""
    security = 0
    errors = 0
    for lbl in labels:
        lowered = lbl.lower()
        if "security" in lowered:
            security += 1
        elif any(k in lowered for k in ("error", "critical", "exhaustion")):
            errors += 1
    return {
        "total": len(labels),
        "security": security,
        "errors": errors,
        "routine": len(labels) - security - errors,
    }


@app.get("/", response_class=HTMLResponse)
def home(request: Request) -> Response:
    """
    Renders the home page with the log classification form.

    Args:
        request (Request): The incoming HTTP request.

    Returns:
        Response: The rendered HTML template for the home page.
    """
    REQUEST_COUNT.labels(method="GET", endpoint="/").inc()
    start_time: float = time.time()

    try:
        update_system_metrics()
        response = _render_ui(request, {})
        REQUEST_LATENCY.labels(endpoint="/").observe(time.time() - start_time)
        return response
    except Exception as e:
        ERROR_COUNT.labels(type=type(e).__name__).inc()
        logging.error(f"Error rendering home page: {e}", exc_info=True)
        raise


async def _read_upload_limited(file: UploadFile, max_bytes: int) -> bytes | None:
    """Read an UploadFile in chunks, returning None if it exceeds max_bytes."""
    chunks: list[bytes] = []
    total = 0
    while chunk := await file.read(_READ_CHUNK_BYTES):
        total += len(chunk)
        if total > max_bytes:
            return None
        chunks.append(chunk)
    return b"".join(chunks)


def _process_csv_bytes(
    contents: bytes,
) -> tuple[list[dict[str, Any]], list[str], str] | str:
    """Parse uploaded CSV bytes, classify rows, and build sanitized export payload."""
    try:
        decoded = contents.decode("utf-8")
    except UnicodeDecodeError:
        return "Uploaded CSV must be valid UTF-8 text."

    df = pd.read_csv(io.StringIO(decoded), dtype=str, keep_default_na=False)

    if "source" not in df.columns or "log_message" not in df.columns:
        return "CSV must contain 'source' and 'log_message' columns."

    for msg in df["log_message"]:
        INPUT_LENGTH.observe(len(str(msg)))

    logs_data = df[["source", "log_message"]].to_dict("records")
    labels = classifier.batch_classify(logs_data)

    df["label"] = labels
    results = df.to_dict(orient="records")

    csv_df = df.copy()
    for col in csv_df.columns:
        csv_df[col] = csv_df[col].map(_sanitize_csv_cell)

    csv_buffer = io.StringIO()
    csv_df.to_csv(csv_buffer, index=False)
    csv_data = base64.b64encode(csv_buffer.getvalue().encode("utf-8")).decode("utf-8")
    return results, labels, csv_data


@app.post("/predict", response_class=HTMLResponse)
async def predict(request: Request, file: Annotated[UploadFile, File()]) -> Response:
    """
    Handles CSV file upload, processes logs, and returns a page with results table and download link.

    Args:
        request (Request): The incoming HTTP request.
        file (UploadFile): The uploaded CSV file containing 'source' and 'log_message'.

    Returns:
        Response: The HTML page with results.
    """
    REQUEST_COUNT.labels(method="POST", endpoint="/predict").inc()
    t0: float = time.time()

    try:
        contents = await _read_upload_limited(file, MAX_CSV_BYTES)
        if contents is None:
            return _render_ui(
                request,
                {"error": f"Uploaded CSV exceeds the {_MAX_CSV_MB}MB size limit."},
            )

        processed = await asyncio.to_thread(_process_csv_bytes, contents)
        if isinstance(processed, str):
            return _render_ui(request, {"error": processed})

        results, labels, csv_data = processed

        t1: float = time.time()

        # Update metrics
        for label in labels:
            PREDICTION_COUNT.labels(prediction=str(label)).inc()
        REQUEST_LATENCY.labels(endpoint="/predict").observe(t1 - t0)
        update_system_metrics()

        timestamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")

        return _render_ui(
            request,
            {
                "results": results,
                "summary": _build_summary(labels),
                "csv_data": csv_data,
                "filename": f"labelled_logs_{timestamp}.csv",
                "uploaded_filename": file.filename,
            },
        )

    except Exception as e:
        ERROR_COUNT.labels(type=type(e).__name__).inc()
        logging.error(f"Error processing uploaded CSV file: {e}", exc_info=True)
        return _render_ui(
            request,
            {"error": "Failed to process uploaded CSV file."},
        )


@app.get("/healthz")
def healthz() -> dict[str, str]:
    """Lightweight liveness probe endpoint for container orchestrators."""
    return {"status": "ok"}


@app.get("/metrics")
def metrics() -> Response:
    """
    Exposes Prometheus metrics for scraping.

    Returns:
        Response: The current metrics registry in Prometheus text format.
    """
    update_system_metrics()
    return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)


# --- API Endpoints ---


@app.post("/classify", response_model=LogResponse)
def classify_log_api(request: LogRequest) -> LogResponse:
    """
    API endpoint to classify a single log message.

    Args:
        request (LogRequest): The JSON body containing source and log_message.

    Returns:
        LogResponse: The classification result.

    Raises:
        HTTPException: If an error occurs during classification.
    """
    REQUEST_COUNT.labels(method="POST", endpoint="/classify").inc()
    t0: float = time.time()
    try:
        INPUT_LENGTH.observe(len(request.log_message))
        label: str = classifier.classify_message(request.source, request.log_message)

        PREDICTION_COUNT.labels(prediction=str(label)).inc()
        REQUEST_LATENCY.labels(endpoint="/classify").observe(time.time() - t0)

        return LogResponse(
            source=request.source, log_message=request.log_message, label=label
        )
    except Exception as e:
        ERROR_COUNT.labels(type=type(e).__name__).inc()
        logging.error(f"Error classifying log message: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Internal classification error.")


@app.post("/classify/batch", response_model=BatchLogResponse)
def classify_batch_logs_api(request: BatchLogRequest) -> BatchLogResponse:
    """
    API endpoint to classify a batch of log messages.

    Args:
        request (BatchLogRequest): The JSON body containing a list of logs.

    Returns:
        BatchLogResponse: A list of classification results.

    Raises:
        HTTPException: If an error occurs during processing.
    """
    REQUEST_COUNT.labels(method="POST", endpoint="/classify/batch").inc()
    t0: float = time.time()
    try:
        for log in request.logs:
            INPUT_LENGTH.observe(len(log.log_message))
        # Convert Pydantic models to dicts for the classifier
        logs_data: list[dict[str, str]] = [log.model_dump() for log in request.logs]
        labels: list[str] = classifier.batch_classify(logs_data)

        results: list[LogResponse] = []
        for log, label in zip(request.logs, labels):
            PREDICTION_COUNT.labels(prediction=str(label)).inc()
            results.append(
                LogResponse(source=log.source, log_message=log.log_message, label=label)
            )

        REQUEST_LATENCY.labels(endpoint="/classify/batch").observe(time.time() - t0)
        return BatchLogResponse(results=results)

    except Exception as e:
        ERROR_COUNT.labels(type=type(e).__name__).inc()
        logging.error(f"Error classifying batch log messages: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Internal classification error.")


if __name__ == "__main__":
    logging.info("Starting FastAPI app...")
    uvicorn.run("vigilis.app.app:app", host="0.0.0.0", port=8000, reload=True)
