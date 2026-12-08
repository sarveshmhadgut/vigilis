# Agent Instructions and Guidelines: Vigilis

This document outlines the required conventions, architecture, and operational protocols for AI coding assistants working within the **Vigilis** repository.

---

## Security & Privacy

- **Strict XML Delimiter Sandboxing**: Enclose untrusted log inputs inside `<log_message>` with `<security_policy>` passive-data directives in `config/prompts.yml` and `LlmProcessor`, and escape `</log_message>` (case-insensitive) before prompt interpolation.
- **Structured Output Guardrails**: Constrain `LlmSchema.label` (`src/vigilis/processors/llm_processor.py`) via `LogCategory` (`Literal[...]` across 17 categories) and `PydanticOutputParser[LlmSchema]`.
- **Upload, Model & UI Hardening**:
  - Stream `/predict` CSV uploads up to `MAX_CSV_BYTES` (10 MB) and enforce `MAX_CSV_ROWS` (`1000`), neutralizing spreadsheet formula prefixes (`=`, `+`, `-`, `@`, `\t`, `\r`).
  - Confine `BertProcessor._load_models()` to `files/models/` via `is_relative_to(...)` before `pickle.load`.
  - Apply strict CSP nonces, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, and `Cache-Control: no-store` on `/predict` and `/classify*`.

---

## Tooling & Package Management

- **Prefer `uv` & `uvx`**: Always use `uv` and `uvx` for running Python commands, managing dependencies, linting, formatting, and executing tests:
  - Install / Sync: `uv sync --all-extras --dev`
  - Run Server: `uv run uvicorn vigilis.app.app:app --reload`
  - Format & Import Sort: `uvx ruff format --check .` and `uvx ruff check --select I .`
  - Lint: `uvx ruff check .`
  - Type Check: `uvx mypy . --explicit-package-bases --ignore-missing-imports`
  - Unit Tests: `uv run pytest tests`
- **Project Test Runner (`run_tests.sh`)**: Run `./run_tests.sh` for full local CI verification.
- **Python Version & Target**: Target Python `>=3.14` as specified in `.python-version` and `pyproject.toml`.
- **Ruff & Linting Standards (`E`, `W`, `F`, `I`, `UP`)**:
  - Zero tolerance for dead code (`F401`, `F841`).
  - Use modern Python 3.14+ built-ins (`list[T]`, `dict[K, V]`, `A | B`) instead of `typing.List` / `typing.Dict` / `Optional` / `Union`.

---

## Repository Architecture

```text
vigilis/
├── .github/workflows/             # CI (ci.yml) and CodeQL SAST (codeql.yml)
├── config/
│   ├── params.yml                 # Model, threshold, batch, and upload parameters
│   └── prompts.yml                # LLM classification prompt template
├── files/
│   ├── models/                    # Serialized scikit-learn classifier (do not alter)
│   ├── dataset/                   # Evaluation & synthetic log CSVs (do not alter)
│   └── artifacts/                 # Generated output CSVs
├── monitoring/
│   └── grafana_dashboard.json     # Pre-configured Grafana dashboard
├── src/vigilis/
│   ├── app/
│   │   ├── app.py                 # FastAPI endpoints & security middleware
│   │   ├── static/css/style.css   # Frosty Dots UI styles
│   │   ├── static/js/app.js       # WebGL2 halftone flow, DnD, and upload controls
│   │   └── templates/index.html   # Jinja2 bulk CSV upload & results UI
│   ├── processors/
│   │   ├── regex_processor.py     # Tier 1: 11 compiled regex rules
│   │   ├── bert_processor.py      # Tier 2: all-MiniLM-L6-v2 + model.pkl (0.5 threshold)
│   │   └── llm_processor.py       # Tier 3: LangChain + gemini-4-hydrogen + PydanticOutputParser
│   ├── utils/
│   │   ├── config.py              # YAML configuration loader
│   │   └── logger.py              # Rotating file + colorlog root logger
│   └── classifier.py              # LogClassifier orchestrator & batch CSV entrypoint
├── tests/
│   ├── conftest.py                # Mock env vars, tracing, and log-file isolation
│   └── test_*.py                  # Unit tests (app, bert, classifier, llm, regex)
├── .dockerignore                  # Docker build context exclusions
├── .env.example                   # Sanitized environment variable template
├── .markdownlint.json             # Markdownlint formatting rules
├── Dockerfile                     # Multi-stage non-root production container
├── pyproject.toml                 # Dependencies, ruff, mypy, and pytest configuration
├── run_tests.sh                   # Local CI verification script
└── uv.lock                        # Pinned deterministic dependency lockfile
```

### Vigilis Classification Cascade & Serving

1. **Tier 1 (`RegexProcessor`)**: Matches 11 deterministic patterns for `User Action`, `System Notification`, and `Security Alert`.
2. **Tier 2 (`BertProcessor`)**: Embeds unmatched logs with `SentenceTransformer("all-MiniLM-L6-v2")` and scores via `files/models/model.pkl`; predictions with `max_proba < 0.5` return `"Unclassified"` and escalate.
3. **Tier 3 (`LlmProcessor`)**: Routes escalated logs through `PromptTemplate | ChatGoogleGenerativeAI(model="gemini-4-hydrogen", temperature=0) | PydanticOutputParser[LlmSchema]`, falling back to `"Unclassified"` on errors.
4. **Lazy Singleton Serving (`src/vigilis/app/app.py`)**: Uses `_LazyClassifier` warmed in FastAPI `lifespan` so `all-MiniLM-L6-v2` loads once on startup without triggering network calls during offline test imports.

---

## Code Standards & Conventions

- **Logging**: Use `vigilis.utils.logger.logging` instead of `print()`; strip `\r`/`\n` control characters when logging untrusted inputs or exceptions.
- **Defensive `.get()`**: Use `.get(key, default)` on YAML/config dictionaries instead of raw bracket subscripting.
- **Module Exports (`__all__`)**: Declare `__all__` at the bottom of every module in `src/vigilis/`.
- **Test Isolation**: Patch external LLM/model calls in unit tests and rely on `tests/conftest.py` (`GOOGLE_API_KEY="goofy-ahh-google-key"`, `LANGCHAIN_API_KEY="goofy-ahh-langchain-key"`).
