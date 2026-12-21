"""Endpoint tests for the FastAPI surface.

/run is exercised against a stubbed agent so the route's own error handling is
tested without an API key; the live smoke test against a real provider stays
behind an environment check. The handler imports run_agent inside the request,
so the patch target is agent_langchain, not main.
"""

import os

import pytest
from fastapi.testclient import TestClient

import agent_langchain
from main import app

client = TestClient(app)


def test_read_rejects_path_outside_data(data_dir):
    r = client.get("/read", params={"path": "../../etc/passwd"})
    assert r.status_code == 403


def test_read_rejects_sibling_directory(data_dir):
    r = client.get("/read", params={"path": "/data-backup/secret.txt"})
    assert r.status_code == 403


def test_read_returns_404_for_missing_file(data_dir):
    r = client.get("/read", params={"path": "/data/nope.txt"})
    assert r.status_code == 404


def test_read_returns_file_contents(data_dir, write):
    write("hello.txt", "contents here")
    r = client.get("/read", params={"path": "/data/hello.txt"})
    assert r.status_code == 200
    assert r.text == "contents here"


def test_read_accepts_a_root_relative_path(data_dir, write):
    write("nested/file.txt", "nested contents")
    r = client.get("/read", params={"path": "nested/file.txt"})
    assert r.status_code == 200
    assert r.text == "nested contents"


def test_run_returns_success_payload(monkeypatch, data_dir):
    monkeypatch.setattr(
        agent_langchain, "run_agent", lambda task: {"status": "success", "message": "did the thing"}
    )
    r = client.post("/run", params={"task": "do a thing"})
    assert r.status_code == 200
    assert r.json() == {"status": "success", "message": "did the thing"}


def test_run_maps_agent_error_to_500(monkeypatch, data_dir):
    monkeypatch.setattr(
        agent_langchain, "run_agent", lambda task: {"status": "error", "message": "tool blew up"}
    )
    r = client.post("/run", params={"task": "do a thing"})
    assert r.status_code == 500


def test_run_maps_unexpected_exception_to_500(monkeypatch, data_dir):
    def boom(task):
        raise RuntimeError("unexpected")

    monkeypatch.setattr(agent_langchain, "run_agent", boom)
    r = client.post("/run", params={"task": "do a thing"})
    assert r.status_code == 500


def test_run_requires_a_task():
    assert client.post("/run").status_code == 422


@pytest.mark.allow_network
@pytest.mark.skipif(
    not os.getenv("OPENROUTER_API_KEY"),
    reason="OPENROUTER_API_KEY not set",
)
def test_run_smoke_openrouter():
    r = client.post("/run", params={"task": "Say hello in one word."})
    assert r.status_code == 200
    assert r.json().get("status") == "success"
