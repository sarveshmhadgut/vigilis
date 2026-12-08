# Vigilis – Tiered Hybrid Log Classification

Vigilis turns noisy, unstructured system logs into structured intelligence through a cascading hybrid classification pipeline. Instead of relying solely on brittle regular expressions or paying the latency and token cost of routing every log message through a Large Language Model, it orchestrates three progressive tiers—deterministic Regex rules, semantic BERT embeddings, and Google Gemini structured reasoning—to classify logs with speed, precision, and full observability.

## Table of Contents

- [What Makes It Interesting](#what-makes-it-interesting)
- [The Problem: Why Architecture Matters](#the-problem-why-architecture-matters)
- [Features](#features)
- [Tech Stack](#tech-stack)
- [Architecture Deep Dive](#architecture-deep-dive)
  - [High-Level System Architecture](#high-level-system-architecture)
  - [Tiered Classification Routing Workflow](#tiered-classification-routing-workflow)
  - [Core Subsystems Deep Dive](#core-subsystems-deep-dive)
  - [Component and Processor Ecosystem](#component-and-processor-ecosystem)
- [How It Works](#how-it-works)
- [API and Configuration Reference](#api-and-configuration-reference)
- [Directory Structure](#directory-structure)
- [Getting Started](#getting-started)

## What Makes It Interesting

Under the hood, Vigilis routes every log message to the cheapest tier capable of classifying it accurately:

- **Zero-Cost Deterministic Fast Path**: Compiled regex patterns immediately resolve predictable operational and security log formats before any ML model runs.
- **Confidence-Gated Semantic Escalation**: Logs that miss regex rules are embedded with `all-MiniLM-L6-v2` and scored by a `scikit-learn` classifier; any prediction below a `0.5` probability threshold is rejected as `"Unclassified"` and escalated.
- **Schema-Enforced LLM Fallback**: Only ambiguous or rare logs reach `gemini-4-hydrogen` via LangChain and `PydanticOutputParser`, guaranteeing typed JSON label extraction across 17 log categories.
- **Production-Ready Serving and Telemetry**: A global `LogClassifier` singleton eliminates per-request model reloads in FastAPI while exporting live Prometheus counters, latency histograms, and process memory gauges alongside a pre-built Grafana dashboard.

## The Problem: Why Architecture Matters

Single-strategy log classifiers break down under real production workloads:

| Production Failure Mode | Standard Naive Approach | Vigilis Tiered Architecture |
| :--- | :--- | :--- |
| **Regex Fragility** | Hardcoded rules fail silently whenever log phrasing drifts | **Semantic Fallback**: `SentenceTransformer` embeddings capture meaning across paraphrased logs |
| **LLM Cost and Latency** | Sends every routine log line to a generative API | **Cascading Funnel (`Regex -> BERT -> LLM`)**: Filters predictable and semantic logs locally before invoking Gemini |
| **Silent Misclassification** | Forces low-confidence ML outputs into wrong buckets | **Probability Gate (`< 0.5`)**: Rejects uncertain BERT predictions and escalates them for deeper reasoning |
| **Unstructured LLM Drift** | Parses raw free-text model responses with fragile string matching | **Pydantic Output Contract**: Enforces strict schema validation via `LlmSchema` and deterministic `temperature=0` |
| **Operational Blindness** | No visibility into latency spikes, class skew, or runtime errors | **Prometheus and Grafana**: Built-in `/metrics` endpoint and ready-to-import dashboard JSON |

## Features

- **Cascading Hybrid Inference**: Executes `RegexProcessor` → `BertProcessor` → `LlmProcessor` in order, short-circuiting as soon as a confident label is found.
- **Dual Interface (REST API + Web UI)**: Supports single-log and batch JSON endpoints alongside a dark-mode Jinja2 interface for bulk CSV classification and instant CSV download.
- **Observable by Default**: Tracks request counts, endpoint latency, predicted label distribution, and process RSS memory via `/metrics`.
- **Container and Cloud Ready**: Ships with a slim Python 3.14 `uv`-powered `Dockerfile` and deployment guide.

## Tech Stack

| Component | Technology | Role |
| :--- | :--- | :--- |
| **Backend** | Python 3.14, FastAPI, Uvicorn | High-throughput REST API, web UI routing, and model lifecycle hosting |
| **Data Processing** | Pandas, NumPy | Bulk CSV ingestion, record transformation, and export buffering |
| **Rule Engine** | Python `re` | Compiled regular-expression fast path for deterministic log patterns |
| **Semantic ML** | SentenceTransformers (`all-MiniLM-L6-v2`), Scikit-learn | Dense sentence embeddings and pickled multi-class classification |
| **Generative AI** | Google Gemini (`gemini-4-hydrogen`), LangChain, Pydantic | Structured reasoning across 17 log categories for complex edge cases |
| **Frontend** | Jinja2, Custom CSS, WebGL2 JS | Frosted-glass bulk CSV upload UI, drag-and-drop, and results viewer |
| **Observability** | Prometheus (`prometheus-client`), `psutil`, Grafana | Real-time telemetry scraping and visualization dashboard |
| **Tooling and Ops** | `uv`, Docker, Ruff, Mypy | Fast dependency resolution, container packaging, linting, and type safety |

## Architecture Deep Dive

### High-Level System Architecture

```mermaid
%%{init: {
  "theme": "base",
  "themeVariables": {
    "edgeLabelBackground": "transparent",
    "lineColor": "#C7C6F5"
  }
}}%%
graph TD
    subgraph CLIENT ["Client & UI Layer"]
        WEB_UI["Web Browser UI<br/>(GET / & POST /predict)"]
        API_CLIENT["REST API Client<br/>(POST /classify & /classify/batch)"]
    end

    subgraph ORCHESTRATOR ["FastAPI & Orchestration Layer (src/vigilis/)"]
        FASTAPI["FastAPI Application<br/>(Jinja2 + Pydantic Validation)"]
        CLASSIFIER["LogClassifier Singleton<br/>(Tiered Router)"]
    end

    subgraph TIER_LOCAL ["Local Classification Tiers (src/vigilis/processors/)"]
        REGEX["RegexProcessor<br/>(11 Compiled Rules)"]
        BERT["BertProcessor<br/>(all-MiniLM-L6-v2 + model.pkl)"]
    end

    subgraph TIER_LLM ["Generative Fallback Tier (src/vigilis/processors/)"]
        GEMINI["LlmProcessor<br/>(LangChain + Gemini 4 Hydrogen)"]
    end

    subgraph TELEMETRY ["Observability & Telemetry"]
        PROM["Prometheus Endpoint<br/>(GET /metrics + psutil)"]
        GRAFANA["Grafana Dashboard<br/>(monitoring/grafana_dashboard.json)"]
    end

    WEB_UI --> FASTAPI
    API_CLIENT --> FASTAPI
    FASTAPI --> CLASSIFIER
    CLASSIFIER --> REGEX
    REGEX -->|"Unmatched"| BERT
    BERT -->|"Confidence < 0.5"| GEMINI
    FASTAPI -.-> PROM
    PROM -.-> GRAFANA

    style CLIENT fill:#000,stroke:#7CD6FF,stroke-dasharray: 4 4,color:#7CD6FF
    style ORCHESTRATOR fill:#000,stroke:#B5A3FF,color:#B5A3FF
    style TIER_LOCAL fill:#000,stroke:#80FFEA,color:#80FFEA
    style TIER_LLM fill:#000,stroke:#FDE6B0,color:#FDE6B0
    style TELEMETRY fill:#000,stroke:#FFA2B8,color:#FFA2B8

    classDef clientNode fill:#7CD6FF22,stroke:#7CD6FF,color:#F0F0FF;
    classDef orchNode fill:#B5A3FF22,stroke:#B5A3FF,color:#FFFFFF;
    classDef storageNode fill:#80FFEA22,stroke:#80FFEA,color:#F0F0FF;
    classDef toolNode fill:#FDE6B022,stroke:#FDE6B0,color:#FFFFFF;
    classDef teleNode fill:#FEB2D922,stroke:#FEB2D9,color:#FFFFFF;

    class WEB_UI,API_CLIENT clientNode;
    class FASTAPI,CLASSIFIER orchNode;
    class REGEX,BERT storageNode;
    class GEMINI toolNode;
    class PROM,GRAFANA teleNode;

    linkStyle default stroke:#aaaaaa,stroke-width:1px;
```

### Tiered Classification Routing Workflow

```mermaid
%%{init: {
  "theme": "base",
  "themeVariables": {
    "edgeLabelBackground": "transparent",
    "lineColor": "#aaaaaa"
  }
}}%%
flowchart TD
    __start__(["__start__"]):::first

    subgraph Tier1 ["tier_1_regex (Deterministic Fast Path)"]
        REGEX_STEP["RegexProcessor.classify<br/><i>Scan 11 compiled rules</i>"]
    end

    ROUTE_REGEX{route_regex}
    __start__ --> REGEX_STEP
    REGEX_STEP --> ROUTE_REGEX

    subgraph Tier2 ["tier_2_bert (Semantic Embedding Classifier)"]
        BERT_STEP["BertProcessor.classify<br/><i>all-MiniLM-L6-v2 + model.pkl</i>"]
    end

    ROUTE_REGEX -->|"pattern matched"| RETURN_LABEL
    ROUTE_REGEX -->|"no match"| BERT_STEP

    ROUTE_BERT{route_bert}
    BERT_STEP --> ROUTE_BERT

    subgraph Tier3 ["tier_3_llm (Generative Reasoning)"]
        LLM_STEP["LlmProcessor.classify<br/><i>gemini-4-hydrogen + LlmSchema</i>"]
    end

    ROUTE_BERT -->|"max_proba >= 0.5"| RETURN_LABEL
    ROUTE_BERT -->|"max_proba < 0.5"| LLM_STEP
    LLM_STEP --> RETURN_LABEL

    RETURN_LABEL["Emit Classification Label<br/><i>Update Prometheus counters</i>"]
    RETURN_LABEL --> __end__
    __end__(["__end__"]):::last

    style Tier1 fill:#000,stroke:#80FFEA,color:#C7C6F5
    style Tier2 fill:#000,stroke:#B5A3FF,color:#C7C6F5
    style Tier3 fill:#000,stroke:#FDE6B0,color:#C7C6F5

    classDef default fill:#B5A3FF,color:#1e1e2e;
    classDef first fill:#AF87FF,color:#1e1e2e;
    classDef last fill:#AF87FF,color:#1e1e2e;
    classDef decisionNode fill:#FCCEA1,color:#1e1e2e;
    classDef actionNode fill:#B5A3FF,color:#1e1e2e;

    class ROUTE_REGEX,ROUTE_BERT decisionNode;
    class REGEX_STEP,BERT_STEP,LLM_STEP,RETURN_LABEL actionNode;

    linkStyle default stroke:#aaaaaa,stroke-width:1px;
```

### Core Subsystems Deep Dive

#### 1. Deterministic Regex Fast Path (`src/vigilis/processors/regex_processor.py`)

`RegexProcessor` evaluates 11 pre-compiled regular expressions sequentially against incoming log messages. Matched rules immediately return `User Action`, `System Notification`, or `Security Alert`—covering login/logout events, account creation, scheduled backups, software updates, file uploads, disk cleanup, system reboots, and security keywords (`unauthorized`, `failed login`, `blocked`, `suspicious`).

#### 2. Semantic BERT Embedding Layer (`src/vigilis/processors/bert_processor.py`)

When regex yields `None`, `BertProcessor` encodes the log string into a dense vector using `SentenceTransformer("all-MiniLM-L6-v2")` and passes it to the pickled `scikit-learn` classifier at `files/models/model.pkl`. It computes class probabilities with `predict_proba` across five classes (`Critical Error`, `Error`, `HTTP Status`, `Resource Usage`, `Security Alert`). If `max_proba < 0.5`, it returns `"Unclassified"` so uncertain inputs escalate cleanly rather than corrupting downstream labels.

#### 3. Generative Gemini Fallback (`src/vigilis/processors/llm_processor.py`)

`LlmProcessor` handles escalated logs using a LangChain LCEL chain (`PromptTemplate | ChatGoogleGenerativeAI | PydanticOutputParser`) backed by `gemini-4-hydrogen` at `temperature=0`. The prompt constrains predictions to 17 predefined operational, security, and workflow categories, includes domain routing hints (such as mapping lead conversion, escalation rule, and task assignment failures to `Workflow Error`), and extracts a typed `LlmSchema` label—falling back to `"Unclassified"` if the model is uninitialized or an API error occurs.

#### 4. FastAPI Serving and Prometheus Observability (`src/vigilis/app/app.py`)

`src/vigilis/app/app.py` exposes a lazy `LogClassifier` singleton (`_LazyClassifier`) warmed in the FastAPI `lifespan` handler so `all-MiniLM-L6-v2` and `model.pkl` stay warm in memory across requests without triggering model loads on module import. A dedicated `CollectorRegistry` tracks `app_request_count`, `app_request_latency_seconds`, `model_prediction_count`, `app_input_length_chars`, `app_error_count`, and `app_memory_usage_bytes` (via `psutil`), exposed at `/metrics` for Prometheus scraping and visualization with [monitoring/grafana_dashboard.json](monitoring/grafana_dashboard.json).

### Component and Processor Ecosystem

| Component | Implementation | File | Purpose | Why Not Naive Execution |
| :--- | :--- | :--- | :--- | :--- |
| `LogClassifier` | `classify_message` / `batch_classify` | `src/vigilis/classifier.py` | Orchestrates tiered fallback routing | Avoids running expensive models on trivial logs |
| `RegexProcessor` | 11 compiled `re.Pattern` rules | `src/vigilis/processors/regex_processor.py` | Zero-latency deterministic matching | Prevents ML inference overhead on fixed templates |
| `BertProcessor` | `all-MiniLM-L6-v2` + `model.pkl` | `src/vigilis/processors/bert_processor.py` | Semantic embedding classification | Uses a `0.5` confidence gate instead of blind argmax |
| `LlmProcessor` | `gemini-4-hydrogen` + `PydanticOutputParser` | `src/vigilis/processors/llm_processor.py` | Context-aware reasoning fallback | Enforces `LlmSchema` structure instead of raw text parsing |
| `FastAPI App` | REST endpoints, Jinja2 UI, `/metrics` | `src/vigilis/app/app.py` | Serves predictions and telemetry | Keeps heavy models warm as a lazy singleton across requests |

## How It Works

Consider three representative log messages passing through `LogClassifier`:

1. **Tier 1 (Regex Hit)**: `"User User42 logged in."` matches `^User User\d+ logged (in|out)\.$` in `RegexProcessor` and immediately returns **`User Action`**.
2. **Tier 2 (BERT Semantic Hit)**: A paraphrased system or security log that does not match any static regex is embedded via `all-MiniLM-L6-v2` and scored by `model.pkl`. Because `max_proba >= 0.5`, `BertProcessor` returns the predicted semantic label (such as **`Critical Error`**, **`HTTP Status`**, **`Resource Usage`**, **`Security Alert`**, or **`Error`**) without calling an external API.
3. **Tier 3 (LLM Escalation)**: An ambiguous domain message such as *"Case escalation rule failed during lead conversion"* scores below `0.5` confidence in `BertProcessor`, returns `"Unclassified"`, and escalates to `LlmProcessor`, which reasons over the context via `gemini-4-hydrogen` and returns **`Workflow Error`**.

## API and Configuration Reference

### HTTP Endpoints

| Method | Endpoint | Input | Output | Description |
| :--- | :--- | :--- | :--- | :--- |
| `GET` | `/` | — | HTML (`index.html`) | Renders the dark-mode CSV upload web interface |
| `POST` | `/predict` | Multipart UTF-8 CSV (`source`, `log_message`; max `10 MB`) | HTML + Base64 CSV download | Classifies uploaded CSV logs and renders a results table |
| `POST` | `/classify` | JSON (`source`: 1–256 chars, `log_message`: 1–100k chars) | `LogResponse` JSON | Classifies a single log message |
| `POST` | `/classify/batch` | JSON (`logs`: list of `LogRequest`, max `1000`) | `BatchLogResponse` JSON | Classifies a batch of log messages |
| `GET` | `/healthz` | — | JSON (`{"status": "ok"}`) | Lightweight liveness probe for container orchestrators |
| `GET` | `/metrics` | — | Prometheus text format | Exposes request, prediction, latency, error, and memory metrics |

### Example API Requests

**Single Prediction (`POST /classify`):**

```bash
curl -X POST http://localhost:8000/classify \
  -H "Content-Type: application/json" \
  -d '{"source": "auth", "log_message": "Failed login attempt from 192.168.1.100"}'
```

**Batch Prediction (`POST /classify/batch`):**

```bash
curl -X POST http://localhost:8000/classify/batch \
  -H "Content-Type: application/json" \
  -d '{
    "logs": [
      {"source": "auth", "log_message": "User User12 logged in."},
      {"source": "crm", "log_message": "Lead conversion workflow stalled at task assignment"}
    ]
  }'
```

### Environment Variables

| Variable | Required | Description |
| :--- | :--- | :--- |
| `GOOGLE_API_KEY` | Yes (for Tier 3 LLM) | Google AI Studio API key used by `ChatGoogleGenerativeAI` (`gemini-4-hydrogen`) |
| `HF_TOKEN` | No | Optional Hugging Face read token for downloading `all-MiniLM-L6-v2` without rate limits |
| `LANGCHAIN_TRACING_V2` | No | Enable LangSmith tracing (`true`/`false`) for Tier 3 LLM calls |
| `LANGCHAIN_API_KEY` | No | LangSmith API key used when `LANGCHAIN_TRACING_V2` is enabled |

### Configuration (`config/params.yml`)

| Key | Default | Description |
| :--- | :--- | :--- |
| `bert.model_name` | `"all-MiniLM-L6-v2"` | SentenceTransformer embedding model for Tier 2 |
| `bert.model_path` | `"files/models/model.pkl"` | Path to serialized scikit-learn classifier |
| `bert.confidence_threshold` | `0.5` | Minimum `max_proba` before escalating to Tier 3 |
| `llm.model` | `"gemini-4-hydrogen"` | Gemini model used by Tier 3 `LlmProcessor` |
| `llm.temperature` | `0` | Sampling temperature for deterministic classification |
| `llm.thinking_level` | `"medium"` | Reasoning level passed to `ChatGoogleGenerativeAI` |
| `llm.batch.chunk_size` | `20` | Logs per Tier 3 `chain.batch` chunk |
| `llm.batch.max_concurrency` | `5` | Max concurrent LLM requests per chunk |
| `app.max_csv_bytes` | `10485760` (`10 MB`) | Maximum `/predict` CSV upload size in bytes |

## Directory Structure

```text
vigilis/
├── src/
│   └── vigilis/
│       ├── app/
│       │   ├── static/
│       │   │   ├── css/style.css    # Frosty Dots UI stylesheet
│       │   │   └── js/app.js        # WebGL2 halftone flow, drag-and-drop, and UI controls
│       │   ├── templates/
│       │   │   └── index.html       # Jinja2 web UI for bulk CSV classification
│       │   └── app.py               # FastAPI server, endpoints, and Prometheus registry
│       ├── processors/
│       │   ├── bert_processor.py    # SentenceTransformer + confidence-gated classifier
│       │   ├── llm_processor.py     # LangChain + Gemini 4 Hydrogen structured chain
│       │   └── regex_processor.py   # Compiled deterministic regex rule engine
│       ├── utils/
│       │   ├── config.py            # YAML configuration loader
│       │   └── logger.py            # Shared logging configuration
│       └── classifier.py            # LogClassifier orchestrator and CLI CSV entrypoint
├── config/
│   ├── params.yml                   # Model, threshold, batch, and upload hyperparameters
│   └── prompts.yml                  # LLM classification prompt template
├── monitoring/
│   └── grafana_dashboard.json       # Pre-configured Grafana observability dashboard
├── files/
│   ├── artifacts/                   # Generated output CSV artifacts
│   ├── dataset/                     # Synthetic and evaluation log CSV datasets
│   └── models/                      # Serialized scikit-learn BERT embedding classifier
├── notebooks/                       # Training and LLM experimentation notebooks
├── tests/                           # Automated unit test suite
├── DOCKER_INSTRUCTIONS.md           # Docker Hub build, push, and deployment guide
├── Dockerfile                       # Python 3.14-slim + uv container specification
├── pyproject.toml                   # Project dependencies, hatchling build, and Ruff/Mypy config
├── run_tests.sh                     # Local formatting, lint, type-check, and pytest gate
└── README.md                        # Project documentation
```

## Getting Started

### 1. Setup

Clone the repository and install dependencies with `uv`:

```bash
git clone https://github.com/sarveshmhadgut/vigilis.git
cd vigilis
uv sync
```

### 2. Configure

Copy `.env.example` to `.env` and add your [Google AI Studio](https://aistudio.google.com/) API key (plus an optional Hugging Face `Read` token for `HF_TOKEN`):

```bash
cp .env.example .env
```

```dotenv
GOOGLE_API_KEY="your_google_api_key_here"
HF_TOKEN="your_hf_read_token_here"
```

### 3. Run

Start the FastAPI server with Uvicorn:

```bash
uv run uvicorn vigilis.app.app:app --reload
```

- Web UI: [http://localhost:8000](http://localhost:8000)
- Interactive API Docs (Swagger): [http://localhost:8000/docs](http://localhost:8000/docs)
- Prometheus Metrics: [http://localhost:8000/metrics](http://localhost:8000/metrics)

### 4. Docker Deployment

See the [Docker Deployment Guide](DOCKER_INSTRUCTIONS.md) for building, pushing, and running containerized deployments.
