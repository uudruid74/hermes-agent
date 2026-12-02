"""Step 5: plan artifact command — op=attach|attach_url|list.

Collapses kanban_attach / kanban_attach_url / kanban_attachments into the
single plan `artifact` call. Reuses the shared attachment store: the same
per-task attachments directory, the same 25 MiB cap, the same metadata rows
(no new storage). Blob writes are redirected to tmp_path via Path.home so
the tests never touch the real HERMES_HOME.
"""

import sqlite3
from pathlib import Path

from tools import plan


def _make_db(tmp_path):
    """Create a file-backed kanban DB; returns its path.

    Each plan call opens its own connection (mirroring production), so the
    DB must survive individual conn.close() calls.
    """
    from hermes_cli.kanban_db import SCHEMA_SQL

    dbp = tmp_path / "kanban.db"
    conn = sqlite3.connect(dbp)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA_SQL)
    conn.commit()
    conn.close()
    return dbp


class _Agent:
    canonical_session_id = None
    session_id = "sess-1"
    profile_name = "neo"
    agent_name = "neo"


def _make_task(dbp):
    from hermes_cli import kanban_db as kb

    conn = sqlite3.connect(dbp)
    conn.row_factory = sqlite3.Row
    try:
        return kb.create_task(conn, title="artifact-target")
    finally:
        conn.close()


def _artifact(monkeypatch, dbp, tmp_path, **kwargs):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    def _open_db(*a, **k):
        conn = sqlite3.connect(dbp)
        conn.row_factory = sqlite3.Row
        return conn

    monkeypatch.setattr(plan, "_get_kanban_db", _open_db)
    args = {"command": "artifact"}
    args.update(kwargs)
    return plan.plan(_Agent(), **args)


def test_artifact_attach_stores_bytes_and_lists(tmp_path, monkeypatch):
    dbp = _make_db(tmp_path)
    tid = _make_task(dbp)
    src = tmp_path / "report.txt"
    src.write_bytes(b"hello artifact")

    out = _artifact(monkeypatch, dbp, tmp_path, op="attach",
                    task_id=tid, path=str(src), content_type="text/plain")
    assert out.startswith("Attached report.txt (14 B) as attachment ")
    att_id = int(out.rsplit("attachment ", 1)[1].strip("."))

    out = _artifact(monkeypatch, dbp, tmp_path, op="list", task_id=tid)
    assert f"{att_id}: report.txt (text/plain, 14 B)" in out
    assert "uploaded_by=neo" in out
    assert "path=" in out
    # The on-disk path must exist and contain the bytes.
    path_part = out.split("path=", 1)[1].strip()
    assert Path(path_part).read_bytes() == b"hello artifact"


def test_artifact_attach_filename_override(tmp_path, monkeypatch):
    dbp = _make_db(tmp_path)
    tid = _make_task(dbp)
    src = tmp_path / "chart.png"
    src.write_bytes(b"png-bytes")

    out = _artifact(monkeypatch, dbp, tmp_path, op="attach",
                    task_id=tid, path=str(src), filename="final.png")
    assert "Attached final.png (9 B)" in out

    out = _artifact(monkeypatch, dbp, tmp_path, op="list", task_id=tid)
    assert "final.png" in out
    assert "chart.png" not in out


def test_artifact_attach_url_fetches_server_side(tmp_path, monkeypatch):
    dbp = _make_db(tmp_path)
    tid = _make_task(dbp)

    fetched = {"url": None}

    def fake_download(url, max_bytes):
        fetched["url"] = url
        fetched["max_bytes"] = max_bytes
        return b"png-bytes", "image/png"

    monkeypatch.setattr(
        "tools.kanban_tools._download_url_with_cap", fake_download
    )

    out = _artifact(monkeypatch, dbp, tmp_path, op="attach_url",
                    task_id=tid, url="https://example.com/chart.png")
    assert fetched["url"] == "https://example.com/chart.png"
    assert fetched["max_bytes"] == 26214400
    assert "Attached chart.png (9 B)" in out

    out = _artifact(monkeypatch, dbp, tmp_path, op="list", task_id=tid)
    assert "chart.png (image/png, 9 B)" in out


def test_artifact_attach_url_filename_override(tmp_path, monkeypatch):
    dbp = _make_db(tmp_path)
    tid = _make_task(dbp)
    monkeypatch.setattr(
        "tools.kanban_tools._download_url_with_cap",
        lambda url, max_bytes: (b"x", None),
    )
    out = _artifact(monkeypatch, dbp, tmp_path, op="attach_url",
                    task_id=tid, url="https://example.com/a/b",
                    filename="custom.bin")
    assert "Attached custom.bin (1 B)" in out


def test_artifact_list_empty(tmp_path, monkeypatch):
    dbp = _make_db(tmp_path)
    tid = _make_task(dbp)
    out = _artifact(monkeypatch, dbp, tmp_path, op="list", task_id=tid)
    assert out == "No attachments on this task."


def test_artifact_task_not_found(tmp_path, monkeypatch):
    dbp = _make_db(tmp_path)
    out = _artifact(monkeypatch, dbp, tmp_path, op="list", task_id="t_nope")
    assert "ERROR: task t_nope not found" in out


def test_artifact_missing_op(tmp_path, monkeypatch):
    dbp = _make_db(tmp_path)
    tid = _make_task(dbp)
    out = _artifact(monkeypatch, dbp, tmp_path, task_id=tid)
    assert "ERROR: 'artifact' requires op=attach|attach_url|list" in out


def test_artifact_attach_missing_file(tmp_path, monkeypatch):
    dbp = _make_db(tmp_path)
    tid = _make_task(dbp)
    out = _artifact(monkeypatch, dbp, tmp_path, op="attach",
                    task_id=tid, path=str(tmp_path / "nope.bin"))
    assert "ERROR: file not found:" in out


def test_artifact_attach_url_missing_url(tmp_path, monkeypatch):
    dbp = _make_db(tmp_path)
    tid = _make_task(dbp)
    out = _artifact(monkeypatch, dbp, tmp_path, op="attach_url",
                    task_id=tid)
    assert "ERROR: 'attach_url' requires url" in out
