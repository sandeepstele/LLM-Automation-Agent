"""Shared fixtures.

Every tool in app/funtion_tasks.py confines its file access to the data root,
which is /data in the container. The tests repoint that root at a temporary
directory through the DATA_DIR environment variable so the real tools can run
against real files without needing /data to exist or be writable.
"""

import json

import pytest


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    """Point the tool sandbox at a temporary directory.

    Yields:
        pathlib.Path of the temporary data root.
    """
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    return tmp_path


@pytest.fixture
def write(data_dir):
    """Return a helper that writes a file inside the data root.

    Returns:
        Callable(name, content) -> str, the '/data/<name>' path the tools take.
    """

    def _write(name: str, content: str, encoding: str = "utf-8") -> str:
        target = data_dir / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding=encoding)
        return f"/data/{name}"

    return _write


@pytest.fixture
def read(data_dir):
    """Return a helper that reads a file from inside the data root.

    Returns:
        Callable(name) -> str.
    """

    def _read(name: str) -> str:
        return (data_dir / name).read_text(encoding="utf-8")

    return _read


@pytest.fixture
def read_json(read):
    """Return a helper that reads and parses a JSON file in the data root."""

    def _read_json(name: str):
        return json.loads(read(name))

    return _read_json


class FakeResponse:
    """Minimal stand-in for requests.Response."""

    def __init__(self, *, json_data=None, text="", content=b"", status=200):
        self._json = json_data
        self.text = text
        self.content = content
        self.status_code = status

    def json(self):
        return self._json

    def raise_for_status(self):
        if self.status_code >= 400:
            import requests

            raise requests.exceptions.HTTPError(f"status {self.status_code}")


@pytest.fixture
def fake_response():
    """Expose FakeResponse to tests."""
    return FakeResponse


@pytest.fixture
def chat_completion():
    """Return a builder for an OpenAI-shaped chat completion body.

    Returns:
        Callable(content) -> dict.
    """

    def _build(content: str) -> dict:
        return {"choices": [{"message": {"content": content}}]}

    return _build


@pytest.fixture(autouse=True)
def _no_accidental_network(monkeypatch, request):
    """Fail any test that reaches the network without saying so.

    A tool that is supposed to be stubbed but is not would otherwise make a
    real request and either hang or pass for the wrong reason. Tests that mean
    to exercise a request path stub requests themselves, which replaces this.
    """
    if "allow_network" in request.keywords:
        return

    def _blocked(*args, **kwargs):
        raise AssertionError(
            "test made an unstubbed network call; stub requests or mark it allow_network"
        )

    import requests

    monkeypatch.setattr(requests, "get", _blocked)
    monkeypatch.setattr(requests, "post", _blocked)
