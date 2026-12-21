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

1. **`ensure_local_path` → `enforce_data_directory`** resolves the path with
   `os.path.realpath` and rejects it unless it is the data root or a descendant. The agent
   is prompted to work in `/data`, and that literal prefix is rewritten onto whatever
   `data_root()` returns, so the same tool code runs in the container and under test.
2. **No delete tool exists.** Not restricted — absent. None of the 19 removes a file, so the
   agent cannot call one.

The comparison is on path components, not on the string:

```python
allowed_root = data_root()                 # DATA_DIR, default /data
abs_path = os.path.realpath(path)
if abs_path != allowed_root and os.path.commonpath([abs_path, allowed_root]) != allowed_root:
    raise ValueError(...)
```

This replaced `abs_path.startswith("/data")`, which was a string prefix test and accepted any
sibling whose name merely began with the root — `/data-backup/x`, `/database/x` and `/datax`
all passed. `realpath` rather than `abspath` also resolves symlinks, so a link planted inside
the root cannot point out of it. [`tests/test_path_guard.py`](tests/test_path_guard.py) holds
the unit cases and [`tests/test_sandbox.py`](tests/test_sandbox.py) asserts every tool that
takes a path actually calls the guard — 81 cases, because a correct guard is no use if a
tool forgets to use it.

It is still a guard against an agent that misreads a task, not a security boundary. See
[Limits](#limits).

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
| `DATA_DIR` | Directory every tool is confined to. Default `/data` |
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
tests/conftest.py        temporary data root, request stubs, no-network guard
tests/test_tools.py      62 cases, one group per tool
tests/test_sandbox.py    81 cases: every path tool refuses to escape the root
tests/test_path_guard.py 15 cases for enforce_data_directory itself
tests/test_api.py        endpoint tests, /run stubbed and /read live
.github/workflows/ci.yml Ruff check and format, pytest, Docker build
```

CI runs Ruff (check and format) over **both `app/` and `tests/`**, pytest (**153 passing, 1
skipped** without a key) and a Docker build on every push and pull request. Coverage is 88%
on `funtion_tasks.py` and 86% overall.

The tool descriptions the model reads are byte-identical before and after the lint pass; the
four long ones in the Pydantic AI backend carry `# noqa: E501` rather than being rewrapped,
because pydantic-ai builds each tool's description from its docstring.
The agent smoke test needs `OPENROUTER_API_KEY` or `OPENAI_API_KEY` as a repository secret;
without one it is skipped rather than failed.

---

## Verified against a live model

The unit tests stub every model call, so they cannot catch a tool the model misuses. The
agent loop was run end to end against `claude-haiku-5-5` through LiteLLM. That found two
bugs no amount of stubbed testing would have:

| Found | Fix |
|---|---|
| **14 of 19 tools returned `None`**, which reaches the model as the string `"None"`. Asked to count Wednesdays, the agent could not tell whether the tool had worked, spent a turn calling a second tool to check, and failed the request | `_tool` now turns a `None` return into a confirmation naming the output path |
| **The model passed `target_value: 3` for Wednesday** and silently counted Thursdays. `datetime.weekday()` is Monday=0, so Wednesday is 2, and nothing in the signature or description said so | The convention is now stated in the tool description, both backend docstrings and the function docstring |

Before and after, same task and same model:

```
before   target_value: 3   ->  wrote "1"   status error     2 turns
after    target_value: 2   ->  wrote "3"   status success   1 turn
```

Four tasks now run clean, each selecting the right tool first time:
`count_occurrences`, `convert_markdown_to_html`, `filter_csv`,
`run_sql_query_on_database`. Both regressions are pinned in
[`tests/test_sandbox.py`](tests/test_sandbox.py).

---

## Limits

- **Most model calls are stubbed.** The agent loop was exercised live (see below), but
  `query_gpt`, `query_gpt_image` and `get_embeddings` were not: they post directly to
  `chat_base_url()`, which resolves to OpenAI or OpenRouter only. Tesseract, ffmpeg, Node
  and Google Speech are likewise unproven here.
- **`run_sql_query_on_database` writes Python tuple reprs**, so a one-column sum lands in
  the file as `(4,)` rather than `4`. That is what the tool documents, but it is rarely what
  a caller wants.
- **Historic note on stubs:** The tests cover each tool's own
  logic against a temporary data root; they do not prove the live OpenAI, OpenRouter,
  Tesseract, ffmpeg or Google Speech paths work. `test_run_smoke_openrouter` is the only
  live check and it skips without a key.
- **The sandbox stops mistakes, not attacks.** Path guards and an absent delete tool protect
  against an agent that misreads a task. They are not a defence against prompt injection
  through fetched web content or a scraped page, which is a live path here —
  `scrape_webpage` and `fetch_data_from_api_and_save` both bring untrusted text into the
  context that chooses the next tool call.
- **`clone_git_repo_and_commit` and `install_and_run_script` execute external code.** They
  are the widest tools in the registry and have no allowlist.
- **No rate limiting, no auth.** `/run` is unauthenticated. Do not expose it beyond
  localhost or a trusted network.
- **Errors collapse to a 500** with the exception message; there is no partial-progress
  reporting on a multi-step task.

---

<p align="center"><sub><b>Sandeep Satheesh</b> · MIT licensed</sub></p>
