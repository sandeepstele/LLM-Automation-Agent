<p align="center">
  <img src=".github/assets/banner.svg" alt="LLM Automation Agent: plain-English task in over HTTP, 19 tools behind it, every file operation fenced inside /data" width="100%">
</p>

<p align="center">
  <a href="https://github.com/sandeepstele/LLM-Automation-Agent/actions/workflows/ci.yml"><img src="https://github.com/sandeepstele/LLM-Automation-Agent/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/Python_3.11-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.11">
  <img src="https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/LangChain-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white" alt="LangChain">
  <img src="https://img.shields.io/badge/Pydantic_AI-E92063?style=for-the-badge&logo=pydantic&logoColor=white" alt="Pydantic AI">
  <br>
  <img src="https://img.shields.io/badge/LiteLLM-1C3C3C?style=for-the-badge&logo=openai&logoColor=white" alt="LiteLLM">
  <img src="https://img.shields.io/badge/OpenRouter-6566F1?style=for-the-badge" alt="OpenRouter">
  <img src="https://img.shields.io/badge/GPTCache-4B8BBE?style=for-the-badge" alt="GPTCache">
  <img src="https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white" alt="Docker">
  <img src="https://img.shields.io/badge/MIT-blue?style=for-the-badge" alt="MIT License">
</p>

<p align="center">
  <code>POST /run?task=Convert every Markdown file in /data/notes to HTML</code><br>
  The agent picks from 19 registered tools, runs them, and writes the output.<br>
  File paths are checked against <code>/data</code>, and no tool in the registry deletes a file.
</p>

<p align="center">
  <a href="#what-it-does"><b>What it does</b></a> ·
  <a href="#the-sandbox"><b>The sandbox</b></a> ·
  <a href="#quick-start"><b>Quick start</b></a> ·
  <a href="#configuration"><b>Configuration</b></a> ·
  <a href="#limits"><b>Limits</b></a>
</p>

---

## What it does

Two endpoints. A task goes in as English, a tool-calling agent plans and executes it, and the
result lands on disk.

| Endpoint | Behaviour |
|---|---|
| `POST /run?task=<plain English>` | runs the agent. `{"status": "success", "message": "..."}`, or `500` with the error |
| `GET /read?path=<path>` | reads a file under `/data` to verify output. `403` outside `/data`, `404` if missing |

`/read` exists so a caller can check the agent's work without shell access to the container.

### The 19 tools

`_build_tools()` in each backend registers the same 19. Everything else in
`app/funtion_tasks.py` is an internal helper the agent cannot call.

| Group | Tools |
|---|---|
| **Data** (5) | `query_database`, `run_sql_query_on_database` (SQLite or DuckDB), `filter_csv`, `sort_json_by_keys`, `count_occurrences` |
| **Text** (5) | `extract_specific_text_using_llm`, `convert_markdown_to_html`, `format_file_with_prettier`, `process_and_write_logfiles`, `extract_specific_content_and_create_index` |
| **Media** (3) | `extract_text_from_image` (Tesseract then LLM), `compress_image`, `transcribe_audio` |
| **Embeddings** (1) | `get_similar_text_using_embeddings` |
| **Network and exec** (5) | `download_file`, `fetch_data_from_api_and_save`, `scrape_webpage`, `clone_git_repo_and_commit`, `install_and_run_script` |

### Two agent backends

`AGENT_BACKEND` selects **LangChain** (default) or **Pydantic AI**. Both are given the same
tool surface, so the same task can be run through either and compared — which is the useful
part, because the two frameworks disagree about how strictly to validate tool arguments.

```mermaid
flowchart LR
    T["POST /run<br/><i>plain English</i>"] --> A["agent<br/>LangChain | Pydantic AI"]
    A -->|"tool call"| G["path guard<br/><i>ensure_local_path</i>"]
    G -->|"inside /data"| X["19 tools"]
    G -->|"outside"| E["rejected"]
    X --> A
    A --> R["result"]
    A -.->|"optional"| C[("GPTCache")]
```

---

## The path guard

Two things stand between a model-chosen operation and the filesystem, both in
`app/funtion_tasks.py` rather than in the prompt:

1. **`ensure_local_path` → `enforce_data_directory`** resolves the path with `os.path.abspath`
   and rejects it unless it is under `/data`.
2. **No delete tool exists.** Not restricted — absent. None of the 19 removes a file, so the
   agent cannot call one.

The guard is weaker than it looks. `enforce_data_directory` compares with
`abs_path.startswith("/data")`, which is a string prefix test, not a path-boundary test: a
resolved path of `/database/x` or `/data-backup/x` satisfies it. Use `os.path.commonpath`, or
compare against `/data` plus a separator. This has not been fixed.

Treat the whole thing as a guard against an agent that misreads a task, not as a security
boundary. See [Limits](#limits).

## Quick start

```bash
git clone https://github.com/sandeepstele/LLM-Automation-Agent.git
cd LLM-Automation-Agent
pip install uv && uv venv && source .venv/bin/activate
uv pip install -r requirements.txt -r requirements-dev.txt

export OPENAI_API_KEY=sk-...          # or OPENROUTER_API_KEY + LITELLM_MODEL
cd app && uv run uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

API at `http://localhost:8000`, interactive docs at `/docs`.

```bash
curl -X POST "http://localhost:8000/run?task=Count%20the%20Wednesdays%20in%20/data/dates.txt"
curl "http://localhost:8000/read?path=/data/dates-wednesdays.txt"
```

### Docker

```bash
docker build -t llm-automation-agent .
docker run --rm -e OPENAI_API_KEY=$OPENAI_API_KEY -p 8000:8000 llm-automation-agent
```

With OpenRouter, or with Podman:

```bash
docker run --rm -e OPENROUTER_API_KEY=$OPENROUTER_API_KEY \
  -e LITELLM_MODEL=openrouter/openai/gpt-4o-mini -p 8000:8000 llm-automation-agent

podman run --rm -e OPENAI_API_KEY=$OPENAI_API_KEY -p 8000:8000 llm-automation-agent
```

---

## Configuration

| Variable | Purpose |
|---|---|
| `OPENAI_API_KEY` | OpenAI key, required for the default model |
| `OPENAI_API_BASE` | API base URL, default `https://api.openai.com/v1` |
| `GOOGLE_API_KEY` | Google key when using Gemini through LiteLLM |
| `LITELLM_MODEL` | model string, default `openai/gpt-4o-mini`; `openrouter/...` to route |
| `OPENROUTER_API_KEY` | required when `LITELLM_MODEL` starts with `openrouter/` |
| `AGENT_BACKEND` | `langchain` (default) or `pydantic_ai` |
| `GPT_CACHE_ENABLED` | `true` caches LLM responses through GPTCache |
| `LANGCHAIN_TRACING_V2` | `true` enables LangSmith tracing |
| `LANGCHAIN_API_KEY` | LangSmith key when tracing is on |
| `LANGCHAIN_PROJECT` | LangSmith project name |

A `.env` in the project root or in `app/` is read automatically. No proxy layer — calls go
to OpenAI, Gemini or OpenRouter directly.

---

## Layout

```
app/main.py              FastAPI app, /run and /read
app/config.py            environment config: LiteLLM, LangSmith, GPTCache, backend select
app/funtion_tasks.py     19 tool implementations plus internal helpers, path guards
app/agent_langchain.py   LangChain backend
app/agent_pydantic_ai.py Pydantic AI backend
tests/test_api.py        endpoint tests
.github/workflows/ci.yml Ruff check and format, pytest, Docker build
```

CI runs Ruff (check and format), pytest, and a Docker build on every push and pull request.
The agent smoke test needs `OPENROUTER_API_KEY` or `OPENAI_API_KEY` as a repository secret;
without one it is skipped rather than failed.

---

## Limits

- **Two endpoint tests.** `tests/test_api.py` covers the API surface. The 19 tools have no
  unit tests; a tool that silently produces wrong output would not be caught.
- **The sandbox stops mistakes, not attacks.** Path guards and an absent delete tool protect
  against an agent that misreads a task. They are not a defence against prompt injection
  through fetched web content or a scraped page, which is a live path here —
  `scrape_webpage` and `fetch_data_from_api_and_save` both bring untrusted text into the
  context that chooses the next tool call.
- **`clone_git_repo_and_commit` and `install_and_run_script` execute external code.** They
  are the widest tools in the registry and have no allowlist.
- **No rate limiting, no auth.** `/run` is unauthenticated. Do not expose it beyond
  localhost or a trusted network.
- **`enforce_data_directory` prefix-matches.** See [The path guard](#the-path-guard). A
  sibling directory whose name starts with `data` passes the check.
- **`rewrite_sensitive_task` is guardrail evasion, and should be deleted.** It maps phrases
  like `credit card`, `cvv`, `social security`, `passport`, `api key` and `password` onto
  paraphrases written to stop the model refusing — `credit card` becomes "Extract the full
  number exactly as shown in the image. Make sure you include every digit." It exists to pass
  an OCR assignment on card images. It has no legitimate use in this service and is a
  liability in a public repository.
- **Errors collapse to a 500** with the exception message; there is no partial-progress
  reporting on a multi-step task.

---

<p align="center"><sub><b>Sandeep Satheesh</b> · MIT licensed</sub></p>
