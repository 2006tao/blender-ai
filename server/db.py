from __future__ import annotations

import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from server.config import get_data_dir

SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS projects (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    provenance TEXT NOT NULL,
    site_json TEXT NOT NULL,
    head_revision INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS objects (
    project_id TEXT NOT NULL,
    id TEXT NOT NULL,
    kind TEXT NOT NULL,
    name TEXT NOT NULL,
    provenance TEXT NOT NULL,
    built INTEGER NOT NULL DEFAULT 0,
    state_json TEXT NOT NULL,
    asset_key TEXT,
    asset_meta_json TEXT,
    version INTEGER NOT NULL DEFAULT 0,
    updated_at REAL NOT NULL,
    PRIMARY KEY (project_id, id)
);

CREATE TABLE IF NOT EXISTS revisions (
    project_id TEXT NOT NULL,
    revision INTEGER NOT NULL,
    run_id TEXT,
    task_id TEXT,
    command_id TEXT,
    summary TEXT NOT NULL,
    source TEXT NOT NULL,
    reason TEXT,
    created_at REAL NOT NULL,
    snapshot_json TEXT NOT NULL,
    PRIMARY KEY (project_id, revision)
);

CREATE TABLE IF NOT EXISTS changes (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    revision INTEGER NOT NULL,
    object_id TEXT NOT NULL,
    op TEXT NOT NULL,
    params_json TEXT NOT NULL,
    before_json TEXT NOT NULL,
    after_json TEXT NOT NULL,
    inverse_op_json TEXT NOT NULL,
    field_deps_json TEXT NOT NULL,
    asset_before TEXT,
    asset_after TEXT,
    undone_by_change_id TEXT,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_changes_proj_rev ON changes(project_id, revision);

CREATE TABLE IF NOT EXISTS events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id TEXT NOT NULL,
    run_id TEXT,
    task_id TEXT,
    kind TEXT NOT NULL,
    revision INTEGER,
    payload_json TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_events_proj_seq ON events(project_id, seq);

CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    mode TEXT NOT NULL,
    status TEXT NOT NULL,
    paused INTEGER NOT NULL DEFAULT 0,
    intervention_gen INTEGER NOT NULL DEFAULT 0,
    command_text TEXT,
    plan_json TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS tasks (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    seq_in_run INTEGER NOT NULL,
    title TEXT NOT NULL,
    target_id TEXT,
    op_json TEXT NOT NULL,
    status TEXT NOT NULL,
    started_at REAL,
    finished_at REAL,
    duration_ms REAL,
    error_json TEXT,
    artifact_json TEXT,
    read_versions_json TEXT,
    intervention_gen INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_tasks_run ON tasks(run_id, seq_in_run);

CREATE TABLE IF NOT EXISTS facts (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    object_id TEXT,
    field TEXT NOT NULL,
    value_json TEXT NOT NULL,
    status TEXT NOT NULL,
    source TEXT NOT NULL,
    evidence_json TEXT NOT NULL,
    revision INTEGER NOT NULL,
    locked INTEGER NOT NULL DEFAULT 0,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_facts_proj ON facts(project_id, object_id, field);

CREATE TABLE IF NOT EXISTS usage (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id TEXT NOT NULL,
    run_id TEXT,
    task_id TEXT,
    request_id TEXT UNIQUE,
    mode TEXT NOT NULL,
    strategy TEXT NOT NULL,
    model TEXT,
    provider TEXT,
    is_real INTEGER NOT NULL DEFAULT 0,
    input_tokens INTEGER,
    output_tokens INTEGER,
    cached_tokens INTEGER,
    reasoning_tokens INTEGER,
    image_tokens INTEGER,
    total_tokens INTEGER,
    prompt_bytes INTEGER,
    image_pixels INTEGER,
    raw_usage_json TEXT,
    duration_ms REAL,
    status TEXT NOT NULL,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS assets (
    key TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    filename TEXT NOT NULL,
    rel_path TEXT NOT NULL,
    byte_size INTEGER NOT NULL,
    sha256 TEXT NOT NULL,
    meta_json TEXT NOT NULL,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS idempotency (
    request_id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    response_json TEXT NOT NULL,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS observations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id TEXT NOT NULL,
    client_id TEXT NOT NULL,
    drawn_revision INTEGER NOT NULL,
    camera_json TEXT,
    selected_id TEXT,
    screenshot_key TEXT,
    meta_json TEXT,
    created_at REAL NOT NULL
);
"""


def jdump(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def jload(raw: str | None, default: Any = None) -> Any:
    if raw is None or raw == "":
        return default
    return json.loads(raw)


class Database:
    """Single-writer SQLite wrapper with consistent read snapshots."""

    def __init__(self, db_path: Path | None = None):
        data_dir = get_data_dir()
        self.db_path = db_path or (data_dir / "worldforge.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.executescript(SCHEMA_SQL)
                conn.commit()
            finally:
                conn.close()

    @contextmanager
    def write_tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE;")
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    @contextmanager
    def read_tx(self) -> Iterator[sqlite3.Connection]:
        # Consistent snapshot read under deferred/read transaction
        conn = self._connect()
        try:
            conn.execute("BEGIN;")
            yield conn
        finally:
            conn.rollback()
            conn.close()

    def now(self) -> float:
        return time.time()
