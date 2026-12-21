"""Tests for the /data path guard in app.funtion_tasks.

Covers enforce_data_directory, which is the only thing standing between a
model-chosen path and the filesystem. The cases marked "sibling" are the
regression this file exists for: the guard used to compare with
abs_path.startswith("/data"), a string prefix test that accepted any directory
whose name merely began with the root.
"""

import os

import pytest

from funtion_tasks import enforce_data_directory

ALLOWED_ROOT = os.path.realpath("/data")


@pytest.mark.parametrize(
    "path",
    [
        "/data",
        "/data/report.txt",
        "/data/sub/dir/output.csv",
        "/data/trailing/",
    ],
)
def test_allows_data_and_its_descendants(path):
    """Paths at or under /data resolve and are returned."""
    resolved = enforce_data_directory(path)
    assert resolved == ALLOWED_ROOT or resolved.startswith(ALLOWED_ROOT + os.sep)


@pytest.mark.parametrize(
    "path",
    [
        "/data-backup/secret.txt",  # sibling: passed the old prefix test
        "/database/dump.sql",       # sibling: passed the old prefix test
        "/datax",                   # sibling: passed the old prefix test
        "/etc/passwd",
        "/data/../etc/passwd",
        "/data/../../root/.ssh/id_rsa",
        "/",
    ],
)
def test_rejects_everything_outside_data(path):
    """Anything that does not resolve inside /data raises."""
    with pytest.raises(ValueError, match="Access denied"):
        enforce_data_directory(path)


def test_rejects_sibling_directory_sharing_the_prefix():
    """A directory whose name starts with 'data' is not inside /data.

    Named separately from the parametrised case so a regression here reads as
    its own failure rather than one row of a table.
    """
    with pytest.raises(ValueError):
        enforce_data_directory("/data_other/file.txt")


def test_normalises_traversal_inside_data():
    """'..' segments that stay inside /data are collapsed, not rejected."""
    assert enforce_data_directory("/data/a/../b.txt") == os.path.join(ALLOWED_ROOT, "b.txt")


def test_nonexistent_path_is_allowed_so_outputs_can_be_written():
    """The guard checks location, not existence; tools write new files."""
    target = "/data/does/not/exist/yet.json"
    assert enforce_data_directory(target) == os.path.realpath(target)


def test_rewrite_sensitive_task_is_gone():
    """The guardrail-evasion helper must not come back.

    It mapped 'credit card', 'cvv', 'social security', 'passport', 'api key'
    and 'password' onto paraphrases written to avoid model refusals. It was
    removed; this asserts it stays removed.
    """
    import funtion_tasks

    assert not hasattr(funtion_tasks, "rewrite_sensitive_task")
