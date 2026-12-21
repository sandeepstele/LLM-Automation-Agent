"""The data-root boundary, checked at every tool that takes a path.

test_path_guard.py covers enforce_data_directory in isolation. This file
checks the tools actually call it, because a tool that forgets the guard is
the failure that matters -- the guard being correct is no use if a tool writes
through os.open directly.
"""

import pytest

import funtion_tasks as ft

ESCAPES = [
    "/etc/passwd",
    "/data-backup/secret.txt",
    "/database/dump.sql",
    "/data/../etc/shadow",
    "/root/.ssh/id_rsa",
]

# (callable, kwargs builder) for every tool that accepts a path. The escaping
# path goes in the position named; the guard must fire before any I/O.
PATH_TOOLS = [
    ("query_database", lambda p: ((p, "/data/o.txt", "SELECT 1", ()), {})),
    ("query_database_output", lambda p: (("/data/in.db", p, "SELECT 1", ()), {})),
    ("run_sql_query_on_database", lambda p: ((p, "SELECT 1", "/data/o.txt"), {})),
    ("filter_csv", lambda p: ((p, "c", "v", "/data/o.json"), {})),
    ("sort_json_by_keys", lambda p: ((p, "/data/o.json", ["k"]), {})),
    ("convert_markdown_to_html", lambda p: ((p, "/data/o.html"), {})),
    ("extract_specific_text_using_llm", lambda p: ((p, "/data/o.txt", "t"), {})),
    ("get_similar_text_using_embeddings", lambda p: ((p, "/data/o.txt", 2), {})),
    ("process_and_write_logfiles", lambda p: ((p, "/data/o.txt"), {})),
    ("extract_specific_content_and_create_index", lambda p: ((p, "/data/o.json", ".md", "# "), {})),
    ("compress_image", lambda p: ((p, "/data/o.jpg"), {})),
    ("extract_text_from_image", lambda p: ((p, "/data/o.txt", "t"), {"ocr_only": True})),
    ("transcribe_audio", lambda p: ((p, "/data/o.txt"), {})),
    ("format_file_with_prettier", lambda p: ((p, "3.4.2"), {})),
    ("count_occurrences", lambda p: ((p, "/data/o.txt"), {"custom_pattern": "x"})),
]

_ALIASES = {"query_database_output": "query_database"}


@pytest.mark.parametrize("tool_name,build", PATH_TOOLS, ids=[t[0] for t in PATH_TOOLS])
@pytest.mark.parametrize("escape", ESCAPES)
def test_tool_refuses_path_outside_data_root(data_dir, tool_name, build, escape):
    """Each tool raises ValueError rather than touching a path outside the root."""
    func = getattr(ft, _ALIASES.get(tool_name, tool_name))
    args, kwargs = build(escape)
    with pytest.raises(ValueError, match="Access denied"):
        func(*args, **kwargs)


def test_download_file_refuses_escape(monkeypatch, data_dir, fake_response):
    import requests

    monkeypatch.setattr(requests, "get", lambda url: fake_response(content=b"x"))
    with pytest.raises(ValueError, match="Access denied"):
        ft.download_file("https://example.test/f", "/etc/cron.d/evil")


def test_scrape_webpage_refuses_escape(monkeypatch, data_dir, fake_response):
    import requests

    monkeypatch.setattr(requests, "get", lambda url: fake_response(text="<p>x</p>"))
    with pytest.raises(ValueError, match="Access denied"):
        ft.scrape_webpage("https://example.test", "/etc/evil.html")


def test_fetch_data_refuses_escape(monkeypatch, data_dir, fake_response):
    import requests

    monkeypatch.setattr(requests, "get", lambda url: fake_response(json_data={}))
    with pytest.raises(ValueError, match="Access denied"):
        ft.fetch_data_from_api_and_save("https://example.test", "/etc/evil.json", "p")


def test_clone_refuses_escape(data_dir):
    with pytest.raises(ValueError, match="Access denied"):
        ft.clone_git_repo_and_commit("https://example.test/r.git", "/opt/evil", "m")


def test_no_tool_deletes_files():
    """The registry has no delete, so the agent cannot call one.

    Checked by name against the tools both backends register, not against the
    module, because the module holds helpers the agent never sees.
    """
    import agent_langchain

    names = {t.name for t in agent_langchain._build_tools()}
    assert not any(
        word in n for n in names for word in ("delete", "remove", "unlink", "rmtree", "rm_")
    )


def test_both_backends_register_the_same_tools():
    """A tool added to one backend and not the other is a silent behaviour fork."""
    import agent_langchain
    import agent_pydantic_ai

    langchain_names = {t.name for t in agent_langchain._build_tools()}
    source = open(agent_pydantic_ai.__file__, encoding="utf-8").read()
    missing = [n for n in langchain_names if f"def {n}_tool(" not in source]
    assert not missing, f"missing from the pydantic_ai backend: {missing}"
    assert len(langchain_names) == 19
