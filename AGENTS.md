# Agent Instructions and Guidelines: Vigilis

Vigilis is a three-tier hybrid log classification service built with Python 3.14 and FastAPI. Incoming logs cascade through deterministic regex rules, semantic BERT embeddings, and Google Gemini structured reasoning, with Prometheus observability and a Jinja2 CSV upload UI.

---

## Security & Privacy

- **Strict Prohibition on Inspecting `.env`**: Never read, open, view, grep, print, or inspect `.env` or any file containing secrets.
- **Secret Hygiene**: Never log, print, or commit `GOOGLE_API_KEY`, `LANGCHAIN_API_KEY`, or other credentials.
- **Test Isolation**: Patch external LLM/model calls in unit tests and pass mock keys (`GOOGLE_API_KEY=goofy-ahh-google-key`, `LANGCHAIN_API_KEY=goofy-ahh-langchain-key`).

---

## Tooling & Verification Commands

- **Package Manager**: `uv` (`pyproject.toml`, `uv.lock`, Python `3.14` in `.python-version`)
- **Install / Sync**: `uv sync --all-extras --dev`
- **Run Server**: `uv run uvicorn vigilis.app.app:app --reload`
- **Full Local Gate**: `./run_tests.sh`
- **Format & Import Sort**: `uvx ruff format --check .` and `uvx ruff check --select I .`
- **Lint**: `uvx ruff check .`
- **Type Check**: `uvx mypy . --explicit-package-bases --ignore-missing-imports`
- **Run Tests**: `GOOGLE_API_KEY=goofy-ahh-google-key LANGCHAIN_API_KEY=goofy-ahh-langchain-key uv run pytest tests`

---

## Repository Architecture

```text
vigilis/
├── src/vigilis/
│   ├── app/
│   │   ├── app.py                 # FastAPI endpoints (/, /predict, /classify, /classify/batch, /healthz, /metrics)
│   │   ├── static/css/style.css   # Frosty Dots UI styles
│   │   ├── static/js/app.js       # WebGL2 halftone flow, drag-and-drop, and upload controls
│   │   └── templates/index.html   # Jinja2 bulk CSV upload & results UI
│   ├── processors/
│   │   ├── regex_processor.py     # Tier 1: 11 compiled regex rules
│   │   ├── bert_processor.py      # Tier 2: all-MiniLM-L6-v2 + files/models/model.pkl (0.5 threshold)
│   │   └── llm_processor.py       # Tier 3: LangChain + gemini-4-hydrogen + PydanticOutputParser
│   ├── utils/config.py            # YAML configuration loader (config/params.yml, prompts.yml)
│   ├── utils/logger.py            # Rotating file + colorlog root logger
│   └── classifier.py              # LogClassifier orchestrator & batch CSV entrypoint
├── config/
│   ├── params.yml                 # Model, threshold, batch, and upload parameters
│   └── prompts.yml                # LLM classification prompt template
├── monitoring/
│   └── grafana_dashboard.json     # Pre-configured Grafana dashboard
├── files/
│   ├── models/                    # Serialized scikit-learn classifier
│   ├── dataset/                   # Evaluation & synthetic log CSVs
│   └── artifacts/                 # Generated output CSVs
├── tests/                         # Unit tests (test_app, test_bert, test_classifier, test_llm, test_regex)
├── run_tests.sh                   # Local CI verification script
└── .github/workflows/             # CI (ci.yml) and CodeQL SAST (codeql.yml)
```

- **Classification Cascade (`src/vigilis/classifier.py`)**:
  1. **Tier 1 (`RegexProcessor`)**: Matches deterministic patterns for `User Action`, `System Notification`, and `Security Alert`.
  2. **Tier 2 (`BertProcessor`)**: Embeds unmatched logs with `SentenceTransformer("all-MiniLM-L6-v2")` and scores via `files/models/model.pkl`; predictions with `max_proba < 0.5` return `"Unclassified"` and escalate.
  3. **Tier 3 (`LlmProcessor`)**: Routes escalated logs through `PromptTemplate | ChatGoogleGenerativeAI(model="gemini-4-hydrogen", temperature=0) | PydanticOutputParser[LlmSchema]`, falling back to `"Unclassified"` on initialization or API errors.
- **Lazy Singleton Serving (`src/vigilis/app/app.py`)**: Uses `_LazyClassifier` warmed in FastAPI `lifespan` so `all-MiniLM-L6-v2` loads once on server startup without triggering network calls when importing `vigilis.app.app` in offline tests. Keep this pattern intact.
- **Key Entry Points**: `src/vigilis/classifier.py`, `src/vigilis/app/app.py`.

---

## Code & Style Conventions

- **Language Target**: Python `>=3.14` (`.python-version`, `pyproject.toml`).
- **Error Handling & Logging**: Use `utils.logger.logging` instead of `print()` in processors and endpoints; return sanitized error messages to HTTP/UI clients (`/predict` streams chunks up to `MAX_CSV_BYTES` from `config/params.yml`, parses CSVs with `dtype=str, keep_default_na=False`, and offloads classification via `asyncio.to_thread`).
- **Schema Contracts**: `LlmSchema.label` (`processors/llm_processor.py`) is constrained by `LogCategory` (`Literal[...]` across 17 categories); FastAPI request/response models use Pydantic (`LogRequest` with `source` 1–256 / `log_message` 1–100k chars, `LogResponse`, `BatchLogRequest` with max 1000 `logs`, `BatchLogResponse`).
- **Lint & Formatting**: Keep `ruff format --check .`, `ruff check --select I .`, `ruff check .`, and `mypy` clean; keep Markdown files compliant with `.markdownlint.json`.
- **Artifacts**: Do not alter `files/models/model.pkl` or `files/dataset/*.csv` unless explicitly requested.

---

## Git & Version Control Safety

- Never run destructive or state-altering Git commands (`commit`, `push`, `reset`, `rebase`, `checkout -b`, `clean`, `branch -d`, `tag`, `stash apply/drop`, `cherry-pick`) without explicit user confirmation.
- Read-only inspection commands (`status`, `diff`, `log`) are permitted.

---

## Workspace Skills

Read and follow the applicable skill `SKILL.md` before modifying files in its domain:

1. **`coding-standards`** (`/Users/sarveshmhadgut/.gemini/config/skills/coding-standards/SKILL.md`): Writing, refactoring, typing, or reviewing Python code.
2. **`ruff-conventions`** (`/Users/sarveshmhadgut/.gemini/config/skills/ruff-conventions/SKILL.md`): Configuring or running Ruff formatting, import sorting, and lint checks.
3. **`managing-python-dependencies`** (`/Users/sarveshmhadgut/.gemini/config/skills/managing-python-dependencies/SKILL.md`): Adding/updating packages or running Python via `uv`/`.venv`.
4. **`prompt-sandboxing-security`** (`/Users/sarveshmhadgut/.gemini/config/skills/prompt-sandboxing-security/SKILL.md`): Modifying `LlmProcessor` prompts, Pydantic guardrails, or LLM input/output handling.
5. **`container-hardening`** (`/Users/sarveshmhadgut/.gemini/config/skills/container-hardening/SKILL.md`): Editing `Dockerfile` or container runtime configuration.
6. **`release-engineering-ci`** (`/Users/sarveshmhadgut/.gemini/config/skills/release-engineering-ci/SKILL.md`): Updating `.github/workflows/ci.yml`, `codeql.yml`, or release automation.
7. **`readme-standards`** (`/Users/sarveshmhadgut/.gemini/config/skills/readme-standards/SKILL.md`): Updating `README.md`, Mermaid diagrams, or Markdown documentation.
8. **`accidental-data-loss-prevention`** (`/Users/sarveshmhadgut/.gemini/config/skills/accidental-data-loss-prevention/SKILL.md`): Before any destructive or state-altering file, Git, or environment command.
9. **`docker-image-creation`** (`/Users/sarveshmhadgut/.gemini/config/skills/docker-image-creation/SKILL.md`): Building, tagging, scanning, and smoke-testing production Docker images.
10. **`frosty-dots-ui`** (`/Users/sarveshmhadgut/.gemini/config/skills/frosty-dots-ui/SKILL.md`): Styling or updating `style.css`, `index.html`, or `app.js` with the dark frosted-glass and halftone-dot UI design system.
11. **`modern-web-guidance`** (`/Users/sarveshmhadgut/.gemini/config/plugins/modern-web-guidance-plugin/skills/modern-web-guidance/SKILL.md`): Modifying HTML, CSS, or client-side JS in `src/vigilis/app/`.
