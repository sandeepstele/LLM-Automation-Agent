"""Unit tests for every tool registered with the agent.

The 19 tools in app/funtion_tasks.py are what the agent can actually call.
Anything that touches the filesystem runs for real against a temporary data
root (see conftest.data_dir); anything that would reach an LLM, an embedding
endpoint or the open internet is stubbed at the seam closest to the tool, so
the tool's own logic still executes.
"""

import json
import os
import sqlite3
import subprocess

import pytest

import funtion_tasks as ft

# --------------------------------------------------------------------------
# Data and SQL
# --------------------------------------------------------------------------


def _make_db(path, rows=(("widget", 3, 2.5), ("gadget", 1, 10.0))):
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE items (name TEXT, qty INTEGER, price REAL)")
    conn.executemany("INSERT INTO items VALUES (?, ?, ?)", rows)
    conn.commit()
    conn.close()


def test_query_database_writes_scalar(data_dir, read):
    _make_db(data_dir / "shop.db")
    ft.query_database("/data/shop.db", "/data/total.txt", "SELECT SUM(qty) FROM items", ())
    assert read("total.txt") == "4"


def test_query_database_reports_no_results(data_dir, read):
    _make_db(data_dir / "shop.db")
    ft.query_database(
        "/data/shop.db", "/data/none.txt", "SELECT name FROM items WHERE qty > ?", (99,)
    )
    assert read("none.txt") == "No results found."


def test_query_database_raises_on_bad_sql(data_dir):
    _make_db(data_dir / "shop.db")
    with pytest.raises(sqlite3.Error):
        ft.query_database("/data/shop.db", "/data/x.txt", "SELECT * FROM nope", ())


def test_run_sql_query_on_database_sqlite_writes_all_rows(data_dir, read):
    _make_db(data_dir / "shop.db")
    ft.run_sql_query_on_database(
        "/data/shop.db", "SELECT name FROM items ORDER BY name", "/data/rows.txt"
    )
    assert read("rows.txt").strip().splitlines() == ["('gadget',)", "('widget',)"]


def test_run_sql_query_on_database_duckdb(data_dir, read):
    ft.run_sql_query_on_database(
        "/data/duck.db", "SELECT 7 AS n", "/data/duck.txt", is_sqlite=False
    )
    assert "7" in read("duck.txt")


def test_filter_csv_matches_only_requested_value(write, read_json):
    write("people.csv", "name,city\nada,london\ngrace,ny\nalan,london\n")
    ft.filter_csv("/data/people.csv", "city", "london", "/data/out.json")
    assert [r["name"] for r in read_json("out.json")] == ["ada", "alan"]


def test_filter_csv_missing_column_yields_empty(write, read_json):
    write("people.csv", "name,city\nada,london\n")
    ft.filter_csv("/data/people.csv", "country", "uk", "/data/out.json")
    assert read_json("out.json") == []


def test_sort_json_by_keys_multi_key(write, read_json):
    write(
        "data.json",
        json.dumps([{"a": 2, "b": 1}, {"a": 1, "b": 9}, {"a": 1, "b": 2}]),
    )
    ft.sort_json_by_keys("/data/data.json", "/data/sorted.json", ["a", "b"])
    assert read_json("sorted.json") == [{"a": 1, "b": 2}, {"a": 1, "b": 9}, {"a": 2, "b": 1}]


# --------------------------------------------------------------------------
# count_occurrences
# --------------------------------------------------------------------------


def test_count_occurrences_weekday(write, read):
    # 2024-01-03, 2024-01-10 are Wednesdays (weekday 2); 2024-01-04 is a Thursday.
    write("dates.txt", "2024-01-03\n2024-01-04\n2024-01-10\n")
    ft.count_occurrences("/data/dates.txt", "/data/n.txt", date_component="weekday", target_value=2)
    assert read("n.txt") == "2"


def test_count_occurrences_year_and_month(write, read):
    write("dates.txt", "2023-05-01\n2024-05-02\n2024-06-03\n")
    ft.count_occurrences("/data/dates.txt", "/data/y.txt", date_component="year", target_value=2024)
    assert read("y.txt") == "2"
    ft.count_occurrences("/data/dates.txt", "/data/m.txt", date_component="month", target_value=5)
    assert read("m.txt") == "2"


def test_count_occurrences_leap_year_needs_no_target(write, read):
    write("dates.txt", "2024-01-01\n2023-01-01\n2000-01-01\n1900-01-01\n")
    ft.count_occurrences("/data/dates.txt", "/data/leap.txt", date_component="leap_year")
    assert read("leap.txt") == "2"  # 2024 and 2000; 1900 is not a leap year


def test_count_occurrences_custom_pattern(write, read):
    write("log.txt", "ERROR boom\ninfo fine\nERROR again\n")
    ft.count_occurrences("/data/log.txt", "/data/e.txt", custom_pattern=r"^ERROR")
    assert read("e.txt") == "2"


def test_count_occurrences_skips_unparseable_lines(write, read):
    write("dates.txt", "2024-01-03\nnot a date at all\n\n2024-01-10\n")
    ft.count_occurrences("/data/dates.txt", "/data/n.txt", date_component="weekday", target_value=2)
    assert read("n.txt") == "2"


@pytest.mark.parametrize(
    "kwargs",
    [
        {},  # neither pattern nor component
        {"date_component": "weekday"},  # component without target_value
    ],
)
def test_count_occurrences_rejects_bad_arguments(write, kwargs):
    write("dates.txt", "2024-01-03\n")
    with pytest.raises(ValueError):
        ft.count_occurrences("/data/dates.txt", "/data/n.txt", **kwargs)


# --------------------------------------------------------------------------
# Text
# --------------------------------------------------------------------------


def test_convert_markdown_to_html(write, read):
    write("note.md", "# Title\n\nSome **bold** text.\n")
    ft.convert_markdown_to_html("/data/note.md", "/data/note.html")
    html = read("note.html")
    assert "<h1" in html and "<strong>bold</strong>" in html


def test_convert_markdown_to_html_creates_missing_parent(write, data_dir):
    write("note.md", "# Hi\n")
    ft.convert_markdown_to_html("/data/note.md", "/data/deep/nested/out.html")
    assert (data_dir / "deep" / "nested" / "out.html").exists()


def test_extract_specific_text_using_llm(monkeypatch, write, read, chat_completion):
    seen = {}

    def fake_query_gpt(user_input, task):
        seen["input"] = user_input
        seen["task"] = task
        return chat_completion("ada@example.com")

    monkeypatch.setattr(ft, "query_gpt", fake_query_gpt)
    write("email.txt", "From: ada@example.com\nSubject: hi\n")
    ft.extract_specific_text_using_llm("/data/email.txt", "/data/sender.txt", "find the sender")
    assert read("sender.txt") == "ada@example.com"
    assert "ada@example.com" in seen["input"]
    assert seen["task"] == "find the sender"


def test_extract_specific_text_truncates_to_max_chars(monkeypatch, write, read, chat_completion):
    seen = {}

    monkeypatch.setattr(
        ft,
        "query_gpt",
        lambda user_input, task: seen.update(input=user_input) or chat_completion("ok"),
    )
    write("big.txt", "x" * 5000)
    ft.extract_specific_text_using_llm("/data/big.txt", "/data/o.txt", "t", max_chars=100)
    assert seen["input"].startswith("x" * 100)
    assert "truncated" in seen["input"]
    assert len(seen["input"]) < 200


def test_extract_specific_text_retries_once_then_raises(monkeypatch, write):
    import requests

    calls = {"n": 0}

    def always_fails(user_input, task):
        calls["n"] += 1
        raise requests.exceptions.ConnectionError("down")

    monkeypatch.setattr(ft, "query_gpt", always_fails)
    monkeypatch.setattr(ft.time, "sleep", lambda _s: None)
    write("in.txt", "hello")
    with pytest.raises(RuntimeError, match="after retry"):
        ft.extract_specific_text_using_llm("/data/in.txt", "/data/o.txt", "t")
    assert calls["n"] == 2


def test_process_and_write_logfiles_takes_most_recent(data_dir, read):
    logs = data_dir / "logs"
    logs.mkdir()
    for i, name in enumerate(["old.log", "mid.log", "new.log"]):
        p = logs / name
        p.write_text(f"{name} line1\n{name} line2\n", encoding="utf-8")
        os.utime(p, (1_700_000_000 + i * 100, 1_700_000_000 + i * 100))
    ft.process_and_write_logfiles("/data/logs", "/data/recent.txt", num_logs=2, num_of_lines=1)
    assert read("recent.txt").splitlines() == ["new.log line1", "mid.log line1"]


def test_process_and_write_logfiles_handles_short_files(data_dir, read):
    logs = data_dir / "logs"
    logs.mkdir()
    (logs / "a.log").write_text("only one line\n", encoding="utf-8")
    ft.process_and_write_logfiles("/data/logs", "/data/out.txt", num_logs=5, num_of_lines=10)
    assert read("out.txt") == "only one line\n"


def test_extract_specific_content_and_create_index(data_dir, read_json):
    docs = data_dir / "docs"
    (docs / "sub").mkdir(parents=True)
    (docs / "a.md").write_text("# Alpha\ntext\n", encoding="utf-8")
    (docs / "sub" / "b.md").write_text("intro\n# Beta\n", encoding="utf-8")
    (docs / "c.md").write_text("no heading here\n", encoding="utf-8")
    ft.extract_specific_content_and_create_index("/data/docs", "/data/index.json", ".md", "# ")
    index = read_json("index.json")
    assert index["a.md"] == "Alpha"
    assert index[os.path.join("sub", "b.md")] == "Beta"
    assert index["c.md"] == ""


def test_index_marker_is_stripped_as_a_prefix_not_a_charset(data_dir, read_json):
    """Regression: lstrip(marker) ate characters belonging to the title.

    With marker '## ', lstrip would also remove a leading '#' from the title
    text, so '## ## Heavy' came back as 'Heavy' instead of '## Heavy'.
    """
    docs = data_dir / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("## ## Heavy\n", encoding="utf-8")
    ft.extract_specific_content_and_create_index("/data/docs", "/data/i.json", ".md", "## ")
    assert read_json("i.json")["a.md"] == "## Heavy"


def test_format_file_with_prettier_invokes_without_shell(monkeypatch, write, data_dir):
    """Regression: a list argv with shell=True ran only 'npx' on POSIX."""
    captured = {}

    class Result:
        returncode = 0
        stderr = ""

    def fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["kwargs"] = kwargs
        return Result()

    monkeypatch.setattr(ft.subprocess, "run", fake_run)
    write("note.md", "# hi\n")
    ft.format_file_with_prettier("/data/note.md", "3.4.2")
    assert captured["kwargs"].get("shell") is not True
    assert captured["cmd"][0] == "npx"
    assert "prettier@3.4.2" in captured["cmd"]
    assert str(data_dir / "note.md") in captured["cmd"]


def test_format_file_with_prettier_creates_missing_file(monkeypatch, data_dir):
    class Result:
        returncode = 0
        stderr = ""

    monkeypatch.setattr(ft.subprocess, "run", lambda cmd, **kw: Result())
    ft.format_file_with_prettier("/data/new.md", "3.4.2")
    assert (data_dir / "new.md").read_text(encoding="utf-8").startswith("# Sample Markdown")


def test_format_file_with_prettier_raises_on_failure(monkeypatch, write):
    class Result:
        returncode = 2
        stderr = "boom"

    monkeypatch.setattr(ft.subprocess, "run", lambda cmd, **kw: Result())
    write("note.md", "# hi\n")
    with pytest.raises(RuntimeError, match="exit code 2"):
        ft.format_file_with_prettier("/data/note.md", "3.4.2")


# --------------------------------------------------------------------------
# Embeddings
# --------------------------------------------------------------------------


def test_get_similar_text_using_embeddings(monkeypatch, write, read):
    import numpy as np

    # cat/kitten point the same way; car is orthogonal to both.
    vectors = {
        "cat": [1.0, 0.0],
        "kitten": [0.99, 0.14],
        "car": [0.0, 1.0],
    }
    monkeypatch.setattr(ft, "get_embeddings", lambda texts: np.array([vectors[t] for t in texts]))
    write("words.txt", "cat\nkitten\ncar\n")
    ft.get_similar_text_using_embeddings("/data/words.txt", "/data/sim.txt", 2)
    assert sorted(read("sim.txt").split("\n")) == ["cat", "kitten"]


def test_get_similar_text_empty_input_writes_empty_file(write, read):
    write("empty.txt", "")
    ft.get_similar_text_using_embeddings("/data/empty.txt", "/data/sim.txt", 3)
    assert read("sim.txt") == ""


# --------------------------------------------------------------------------
# Media
# --------------------------------------------------------------------------


def _png(path, size=(24, 16), mode="RGB", colour=(200, 30, 30)):
    from PIL import Image

    Image.new(mode, size, colour).save(path)


def test_compress_image_to_jpeg_from_rgba(data_dir):
    """Regression: Pillow raises saving an RGBA image as JPEG."""
    _png(data_dir / "in.png", mode="RGBA", colour=(200, 30, 30, 128))
    ft.compress_image("/data/in.png", "/data/out.jpg", quality=40)
    from PIL import Image

    with Image.open(data_dir / "out.jpg") as img:
        assert img.format == "JPEG"
        assert img.mode == "RGB"


def test_compress_image_png_roundtrip(data_dir):
    _png(data_dir / "in.png")
    ft.compress_image("/data/in.png", "/data/out.png")
    from PIL import Image

    with Image.open(data_dir / "out.png") as img:
        assert img.format == "PNG"
        assert img.size == (24, 16)


def test_extract_text_from_image_ocr_only(monkeypatch, data_dir, read):
    _png(data_dir / "card.png")
    monkeypatch.setattr(ft.pytesseract, "image_to_string", lambda img, **kw: "  hello world  ")
    ft.extract_text_from_image("/data/card.png", "/data/text.txt", "read it", ocr_only=True)
    assert read("text.txt") == "hello world"


def test_extract_text_from_image_strip_spaces(monkeypatch, data_dir, read):
    _png(data_dir / "card.png")
    monkeypatch.setattr(ft.pytesseract, "image_to_string", lambda img, **kw: "1234 5678")
    ft.extract_text_from_image(
        "/data/card.png", "/data/n.txt", "read it", strip_spaces=True, ocr_only=True
    )
    assert read("n.txt") == "12345678"


def test_extract_text_from_image_uses_llm_when_not_ocr_only(
    monkeypatch, data_dir, read, chat_completion
):
    _png(data_dir / "card.png")
    monkeypatch.setattr(ft, "query_gpt_image", lambda path, task: chat_completion("from the model"))
    ft.extract_text_from_image("/data/card.png", "/data/t.txt", "read it")
    assert read("t.txt") == "from the model"


def test_ocr_returns_empty_string_on_failure(monkeypatch, data_dir):
    _png(data_dir / "x.png")

    def boom(img, **kw):
        raise RuntimeError("tesseract missing")

    monkeypatch.setattr(ft.pytesseract, "image_to_string", boom)
    assert ft.extract_text_with_tesseract(str(data_dir / "x.png")) == ""


def test_transcribe_audio_writes_text(monkeypatch, data_dir, read):
    (data_dir / "clip.wav").write_bytes(b"not really audio")

    class FakeAudioFile:
        def __init__(self, path):
            self.path = path

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    class FakeRecognizer:
        def record(self, source):
            return "AUDIO"

        def recognize_google(self, audio, **kw):
            assert audio == "AUDIO"
            assert kw.get("language") == "en-US"
            return "transcribed words"

    monkeypatch.setattr(ft.sr, "AudioFile", FakeAudioFile)
    monkeypatch.setattr(ft.sr, "Recognizer", FakeRecognizer)
    ft.transcribe_audio("/data/clip.wav", "/data/out.txt")
    assert read("out.txt") == "transcribed words"


def test_transcribe_audio_raises_on_unclear_speech(monkeypatch, data_dir):
    (data_dir / "clip.wav").write_bytes(b"x")

    class FakeAudioFile:
        def __init__(self, path):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    class FakeRecognizer:
        def record(self, source):
            return "AUDIO"

        def recognize_google(self, audio, **kw):
            raise ft.sr.UnknownValueError()

    monkeypatch.setattr(ft.sr, "AudioFile", FakeAudioFile)
    monkeypatch.setattr(ft.sr, "Recognizer", FakeRecognizer)
    with pytest.raises(RuntimeError, match="unclear"):
        ft.transcribe_audio("/data/clip.wav", "/data/out.txt")


# --------------------------------------------------------------------------
# Network
# --------------------------------------------------------------------------


def test_download_file(monkeypatch, data_dir, fake_response):
    import requests

    monkeypatch.setattr(requests, "get", lambda url: fake_response(content=b"PAYLOAD"))
    ft.download_file("https://example.test/f.bin", "/data/sub/f.bin")
    assert (data_dir / "sub" / "f.bin").read_bytes() == b"PAYLOAD"


def test_download_file_rejects_path_outside_data(monkeypatch, data_dir, fake_response):
    import requests

    monkeypatch.setattr(requests, "get", lambda url: fake_response(content=b"x"))
    with pytest.raises(ValueError, match="Access denied"):
        ft.download_file("https://example.test/f", "/etc/passwd")


def test_fetch_data_from_api_and_save_get(monkeypatch, read_json, fake_response):
    import requests

    monkeypatch.setattr(requests, "get", lambda url: fake_response(json_data={"ok": True}))
    ft.fetch_data_from_api_and_save("https://example.test/api", "/data/api.json", "prompt")
    assert read_json("api.json") == {"ok": True}


def test_fetch_data_falls_back_to_post(monkeypatch, read_json, fake_response):
    import requests

    def failing_get(url):
        raise requests.exceptions.ConnectionError("no")

    seen = {}

    def fake_post(url, headers=None, json=None):
        seen["headers"] = headers
        seen["json"] = json
        return fake_response(json_data={"via": "post"})

    monkeypatch.setattr(requests, "get", failing_get)
    monkeypatch.setattr(requests, "post", fake_post)
    ft.fetch_data_from_api_and_save(
        "https://example.test/api",
        "/data/api.json",
        "prompt",
        params={"headers": {"A": "1"}, "data": {"b": 2}},
    )
    assert read_json("api.json") == {"via": "post"}
    assert seen["headers"] == {"A": "1"}
    assert seen["json"] == {"b": 2}


def test_fetch_data_raises_when_both_fail(monkeypatch, data_dir, fake_response):
    import requests

    def failing(*a, **kw):
        raise requests.exceptions.ConnectionError("no")

    monkeypatch.setattr(requests, "get", failing)
    monkeypatch.setattr(requests, "post", failing)
    with pytest.raises(RuntimeError, match="Fetch failed"):
        ft.fetch_data_from_api_and_save(
            "https://example.test/api",
            "/data/api.json",
            "p",
            params={"headers": {}, "data": {}},
        )


def test_scrape_webpage_prettifies(monkeypatch, read, fake_response):
    import requests

    monkeypatch.setattr(
        requests, "get", lambda url: fake_response(text="<html><body><p>hi</p></body></html>")
    )
    ft.scrape_webpage("https://example.test", "/data/page.html")
    out = read("page.html")
    assert "<p>" in out and "hi" in out
    assert out.count("\n") > 2  # prettify indents onto separate lines


def test_install_and_run_script_downloads_into_the_data_root(monkeypatch, data_dir):
    """Regression: curl -O wrote to the process CWD, outside the sandbox."""
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append((cmd, kwargs))

        class R:
            returncode = 0

        return R()

    monkeypatch.setattr(ft.subprocess, "run", fake_run)
    ft.install_and_run_script("rich", ["--flag"], script_url="https://example.test/s.py")

    curl = next(c for c, _ in calls if c[0] == "curl")
    target = curl[curl.index("-o") + 1]
    assert target == str(data_dir / "s.py")

    run_cmd, run_kwargs = next((c, k) for c, k in calls if c[0] == "uv")
    assert run_cmd == ["uv", "run", str(data_dir / "s.py"), "--flag"]
    assert run_kwargs.get("cwd") == str(data_dir)


def test_clone_git_repo_and_commit(data_dir, tmp_path):
    source = tmp_path / "origin"
    source.mkdir()

    def git(*args, cwd):
        subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)

    git("init", "-q", cwd=source)
    git("config", "user.email", "t@example.test", cwd=source)
    git("config", "user.name", "t", cwd=source)
    (source / "file.txt").write_text("hello\n", encoding="utf-8")
    git("add", "-A", cwd=source)
    git("commit", "-q", "-m", "initial", cwd=source)

    ft.clone_git_repo_and_commit(str(source), "/data/clone", "sync")
    assert (data_dir / "clone" / "file.txt").read_text(encoding="utf-8") == "hello\n"


def test_clone_refuses_non_empty_destination(data_dir):
    dest = data_dir / "clone"
    dest.mkdir()
    (dest / "existing.txt").write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="non-empty"):
        ft.clone_git_repo_and_commit("https://example.test/r.git", "/data/clone", "m")
