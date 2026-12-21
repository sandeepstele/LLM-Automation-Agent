"""LangChain tool-calling agent with LiteLLM. Wraps funtion_tasks as LC tools."""

from __future__ import annotations

import functools
import inspect
import logging
from typing import Any, Optional

from langchain_classic.agents.agent import AgentExecutor
from langchain_classic.agents.tool_calling_agent.base import create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import StructuredTool

from config import (
    LITELLM_MODEL,
    litellm_api_base,
    litellm_api_key,
    setup_litellm_env,
)
from funtion_tasks import (
    clone_git_repo_and_commit,
    compress_image,
    convert_markdown_to_html,
    count_occurrences,
    download_file,
    extract_specific_content_and_create_index,
    extract_specific_text_using_llm,
    extract_text_from_image,
    fetch_data_from_api_and_save,
    filter_csv,
    format_file_with_prettier,
    get_similar_text_using_embeddings,
    install_and_run_script,
    process_and_write_logfiles,
    query_database,
    run_sql_query_on_database,
    scrape_webpage,
    sort_json_by_keys,
    transcribe_audio,
)

logger = logging.getLogger(__name__)

_agent_executor: Optional[AgentExecutor] = None


def _query_database(
    db_file: str,
    output_file: str,
    query: str,
    query_params: list,
) -> str:
    """Execute SQL on SQLite and write result to file. query_params: list of values in order."""
    query_database(db_file, output_file, query, tuple(query_params))
    return f"Query executed; result written to {output_file}"


def _run_sql_query_on_database(
    database_file: str,
    query: str,
    output_file: str,
    is_sqlite: bool = True,
) -> str:
    """Run SQL on SQLite or DuckDB and write all result rows to the output file.

    is_sqlite selects the backend.
    """
    run_sql_query_on_database(database_file, query, output_file, is_sqlite)
    return f"SQL executed; rows written to {output_file}"


def _fetch_data_from_api_and_save(
    url: str,
    output_file: str,
    generated_prompt: str,
    params: Optional[dict] = None,
) -> str:
    """Fetch API (GET or POST) and save JSON to file."""
    fetch_data_from_api_and_save(url, output_file, generated_prompt, params)
    return f"Data saved to {output_file}"


def _install_and_run_script(
    package: str,
    args: list,
    script_url: str,
) -> str:
    """Install package, download script from URL, run with uv."""
    install_and_run_script(package, args, script_url=script_url)
    return "Script executed successfully"


def _download_file_tool(url: str, output_path: str) -> str:
    """Download a file from the given URL and save it to output_path."""
    return download_file(url, output_path)


def _build_tools() -> list:
    def _tool(name: str, desc: str, func: Any) -> Any:
        # why: most tools in funtion_tasks write a file and return None, which
        # reaches the model as the string "None". It cannot then tell success
        # from failure, and in testing it burned a turn calling a second tool
        # to check, then failed. Turn a None return into a confirmation that
        # names the output path.
        @functools.wraps(func)
        def _confirming(*args: Any, **kwargs: Any) -> Any:
            result = func(*args, **kwargs)
            if result is not None:
                return result
            target = kwargs.get("output_file") or kwargs.get("output_path")
            if target is None:
                bound = inspect.signature(func).bind_partial(*args, **kwargs)
                bound.apply_defaults()
                target = bound.arguments.get("output_file") or bound.arguments.get("output_path")
            return f"{name} completed; wrote {target}" if target else f"{name} completed"

        return StructuredTool.from_function(name=name, description=desc, func=_confirming)

    return [
        _tool(
            "download_file",
            "Download a file from the given URL and save it to output_path.",
            _download_file_tool,
        ),
        _tool(
            "install_and_run_script",
            (
                "Install package, download script from URL, run with uv. "
                "Use when task says download or https."
            ),
            _install_and_run_script,
        ),
        _tool(
            "format_file_with_prettier",
            "Format a file using Prettier. Create sample markdown if missing.",
            format_file_with_prettier,
        ),
        _tool(
            "query_database",
            "Execute a SQL query on SQLite and write result to output file.",
            _query_database,
        ),
        _tool(
            "run_sql_query_on_database",
            (
                "Run SQL on SQLite or DuckDB; write all result rows to output file. "
                "is_sqlite selects backend."
            ),
            _run_sql_query_on_database,
        ),
        _tool(
            "extract_specific_text_using_llm",
            (
                "Extract specific text from a file using an LLM; write to output file. "
                "max_chars: truncate input if set."
            ),
            extract_specific_text_using_llm,
        ),
        _tool(
            "get_similar_text_using_embeddings",
            "Find most similar lines in a file using embeddings; write to output file.",
            get_similar_text_using_embeddings,
        ),
        _tool(
            "extract_text_from_image",
            (
                "Extract text from an image (OCR + LLM); write to output file. "
                "strip_spaces: remove spaces (A8-style). ocr_only: skip LLM, write OCR only."
            ),
            extract_text_from_image,
        ),
        _tool(
            "extract_specific_content_and_create_index",
            "Index files by extension; extract content marker (e.g. H1); write index JSON.",
            extract_specific_content_and_create_index,
        ),
        _tool(
            "process_and_write_logfiles",
            "Process N most recent log files, write X lines each to output file.",
            process_and_write_logfiles,
        ),
        _tool(
            "sort_json_by_keys",
            "Sort JSON array by given keys; write to output file.",
            sort_json_by_keys,
        ),
        _tool(
            "count_occurrences",
            (
                "Count date components or regex pattern in file; write count to output file. "
                "target_value for weekday is Monday=0, Tuesday=1, Wednesday=2, Thursday=3, "
                "Friday=4, Saturday=5, Sunday=6. For month use 1-12, for year the full year."
            ),
            count_occurrences,
        ),
        _tool(
            "fetch_data_from_api_and_save",
            "Fetch data from API (GET or POST) and save JSON to file.",
            _fetch_data_from_api_and_save,
        ),
        _tool(
            "clone_git_repo_and_commit",
            "Clone a git repo, add all, commit with message.",
            clone_git_repo_and_commit,
        ),
        _tool(
            "scrape_webpage",
            "Scrape a webpage and save prettified HTML to file.",
            scrape_webpage,
        ),
        _tool(
            "compress_image",
            "Compress or resize image; save with given quality (1-95).",
            compress_image,
        ),
        _tool(
            "transcribe_audio",
            "Transcribe audio (MP3/WAV) to text; write to output file. language: e.g. en-US.",
            transcribe_audio,
        ),
        _tool(
            "convert_markdown_to_html",
            "Convert Markdown file to HTML.",
            convert_markdown_to_html,
        ),
        _tool(
            "filter_csv",
            "Filter CSV by column=value; write matching rows as JSON to output file.",
            filter_csv,
        ),
    ]


def _get_llm():
    from langchain_litellm import ChatLiteLLM

    setup_litellm_env()
    return ChatLiteLLM(
        model=LITELLM_MODEL,
        api_key=litellm_api_key() or None,
        api_base=litellm_api_base(),
    )


def _get_agent_executor() -> AgentExecutor:
    global _agent_executor
    if _agent_executor is not None:
        return _agent_executor

    llm = _get_llm()
    tools = _build_tools()
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                (
                    "Use the available tools to complete the user's task. "
                    "All paths must be under /data. Do not delete files."
                ),
            ),
            ("human", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad"),
        ]
    )
    agent = create_tool_calling_agent(llm, tools, prompt)
    _agent_executor = AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        max_iterations=10,
        return_intermediate_steps=False,
        handle_parsing_errors=True,
    )
    return _agent_executor


def run_agent(task: str) -> dict[str, Any]:
    """Run the LangChain agent on a plain-English task. Returns {status, message}."""
    exe = _get_agent_executor()
    try:
        result = exe.invoke({"input": task})
        out = result.get("output") or "Done."
        return {"status": "success", "message": out}
    except Exception as e:
        logger.exception("Agent run failed")
        return {"status": "error", "message": str(e)}
