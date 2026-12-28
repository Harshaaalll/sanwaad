"""Retention that is declared must be retention that happens."""

import asyncio
import json
import sqlite3
from datetime import datetime, timedelta, timezone

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from sanwaad import memory

NOW = datetime(2026, 10, 1, tzinfo=timezone.utc)


def _checkpoints_db(path, threads):
    """threads: {thread_id: (age_days, waiting_on_a_person)}"""
    serde = JsonPlusSerializer()
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE checkpoints (thread_id TEXT, checkpoint_ns TEXT DEFAULT '',
            checkpoint_id TEXT, parent_checkpoint_id TEXT, type TEXT, checkpoint BLOB, metadata BLOB);
        CREATE TABLE writes (thread_id TEXT, checkpoint_ns TEXT DEFAULT '', checkpoint_id TEXT,
            task_id TEXT, idx INTEGER, channel TEXT, type TEXT, value BLOB);
    """)
    for thread, (age, waiting) in threads.items():
        ts = (NOW - timedelta(days=age)).isoformat()
        kind, blob = serde.dumps_typed({"ts": ts, "id": "c2"})
        for cid in ("c1", "c2"):
            conn.execute("INSERT INTO checkpoints (thread_id, checkpoint_id, type, checkpoint) "
                         "VALUES (?,?,?,?)", (thread, cid, kind, blob))
        conn.execute("INSERT INTO writes (thread_id, checkpoint_id, task_id, idx, channel) "
                     "VALUES (?,?,?,?,?)", (thread, "c2", "t", 0,
                                            "__interrupt__" if waiting else "triage"))
    conn.commit()
    conn.close()


def _threads(path):
    conn = sqlite3.connect(path)
    try:
        return {r[0] for r in conn.execute("SELECT DISTINCT thread_id FROM checkpoints")}
    finally:
        conn.close()


def test_a_finished_case_past_retention_is_deleted_with_its_writes(tmp_path):
    db = tmp_path / "cp.sqlite"
    _checkpoints_db(db, {"old": (120, False), "recent": (5, False)})
    kept, removed, _ = memory._prune_checkpoints(db, NOW - timedelta(days=90), dry_run=False)
    assert (kept, removed) == (1, 1)
    assert _threads(db) == {"recent"}
    conn = sqlite3.connect(db)
    assert conn.execute("SELECT COUNT(*) FROM writes WHERE thread_id='old'").fetchone()[0] == 0


def test_a_case_waiting_on_a_person_is_never_pruned_however_old(tmp_path):
    db = tmp_path / "cp.sqlite"
    _checkpoints_db(db, {"parked": (400, True)})
    kept, removed, parked = memory._prune_checkpoints(db, NOW - timedelta(days=90), dry_run=False)
    assert (kept, removed, parked) == (1, 0, 1)
    assert _threads(db) == {"parked"}


def test_a_dry_run_deletes_nothing(tmp_path):
    db = tmp_path / "cp.sqlite"
    _checkpoints_db(db, {"old": (120, False)})
    _, removed, _ = memory._prune_checkpoints(db, NOW - timedelta(days=90), dry_run=True)
    assert removed == 1 and _threads(db) == {"old"}


def test_a_checkpoint_database_that_is_not_one_is_left_alone(tmp_path):
    db = tmp_path / "cp.sqlite"
    db.write_bytes(b"not a database at all")
    assert memory._prune_checkpoints(db, NOW, dry_run=False) == (0, 0, 0)
    assert memory._prune_checkpoints(tmp_path / "missing.sqlite", NOW, dry_run=False) == (0, 0, 0)


def test_old_conversation_turns_are_deleted_not_just_ignored(tmp_path):
    path = tmp_path / "conversations.json"
    path.write_text(json.dumps({
        "u/a": [{"at": (NOW - timedelta(days=45)).isoformat(), "intent": "x", "outcome": "old"},
                {"at": (NOW - timedelta(days=2)).isoformat(), "intent": "x", "outcome": "new"}],
        "u/gone": [{"at": (NOW - timedelta(days=60)).isoformat(), "intent": "x", "outcome": "old"}],
        "u/undated": [{"intent": "x", "outcome": "no date"}],
    }))
    kept, removed, undated = memory._pruner_for(path)(path, NOW - timedelta(days=30), False)
    data = json.loads(path.read_text())
    assert (kept, removed, undated) == (2, 2, 1)
    assert set(data) == {"u/a", "u/undated"}
    assert [t["outcome"] for t in data["u/a"]] == ["new"]


def test_the_memory_map_marks_both_formerly_unpruned_tiers_prunable():
    tiers = {t.name: t for t in memory.MEMORY_MAP}
    assert tiers["Workflow state"].prunable and tiers["Workflow state"].retention_days == 90
    assert tiers["Conversation memory"].prunable and tiers["Conversation memory"].retention_days == 30
    assert all(t.prunable for t in memory.MEMORY_MAP if t.retention_days)


def test_the_server_prunes_on_a_schedule_and_survives_a_failed_pass(monkeypatch):
    from sanwaad.api import server

    calls = []

    def flaky():
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("disk busy")
        return [{"tier": "Traces", "removed": 2}]

    monkeypatch.setattr(memory, "prune", flaky)

    async def go():
        task = asyncio.create_task(server._prune_forever(0.00001))
        for _ in range(200):
            if len(calls) >= 2:
                break
            await asyncio.sleep(0.01)
        task.cancel()

    asyncio.run(go())
    assert len(calls) >= 2
