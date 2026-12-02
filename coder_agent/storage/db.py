"""SQLite-backed session persistence and project memory."""

from __future__ import annotations

import json
import logging
import sqlite3
import time
from pathlib import Path
from typing import Any

from coder_agent.storage.models import (
    CheckpointRecord,
    ExecutionRunRecord,
    ExecutionTransitionRecord,
    FileIndexRecord,
    MessageRecord,
    ProjectMemoryRecord,
    SessionRecord,
    ToolCallRecord,
)
from coder_agent.types import ToolCall, ToolResult

logger = logging.getLogger("coder_agent.storage")


class SessionStore:
    """Manages SQLite storage for sessions, messages, and project memory."""

    def __init__(self, project_dir: str | Path):
        self.project_dir = Path(project_dir).resolve()
        self.store_dir = self.project_dir / ".coder-agent"
        self.db_path = self.store_dir / "sessions.db"
        self._init_db()
        self._ensure_gitignore()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA busy_timeout=5000")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def _ensure_gitignore(self) -> None:
        """Ensure .coder-agent is added to .gitignore if present."""
        gitignore = self.project_dir / ".gitignore"
        try:
            if gitignore.is_file():
                content = gitignore.read_text(encoding="utf-8")
                if ".coder-agent" not in content:
                    with open(gitignore, "a", encoding="utf-8") as f:
                        f.write("\n# Coder Agent session cache\n.coder-agent/\n")
        except Exception:
            pass

    def _init_db(self) -> None:
        """Create database tables if they do not exist."""
        self.store_dir.mkdir(parents=True, exist_ok=True)
        with self._get_connection() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    created_at REAL,
                    updated_at REAL,
                    project_dir TEXT,
                    provider TEXT,
                    model TEXT,
                    status TEXT
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT,
                    role TEXT,
                    content TEXT,
                    tool_calls_json TEXT,
                    results_json TEXT,
                    created_at REAL,
                    FOREIGN KEY (session_id) REFERENCES sessions(id)
                );

                CREATE TABLE IF NOT EXISTS checkpoints (
                    id TEXT PRIMARY KEY,
                    session_id TEXT,
                    description TEXT,
                    created_at REAL,
                    FOREIGN KEY (session_id) REFERENCES sessions(id)
                );

                CREATE TABLE IF NOT EXISTS project_memory (
                    key TEXT PRIMARY KEY,
                    value TEXT,
                    updated_at REAL
                );

                CREATE TABLE IF NOT EXISTS execution_runs (
                    run_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    parent_run_id TEXT DEFAULT '',
                    requirement TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    status TEXT NOT NULL,
                    termination_reason TEXT DEFAULT '',
                    current_phase TEXT DEFAULT 'DIRECT',
                    cycle INTEGER NOT NULL DEFAULT 0,
                    total_iterations INTEGER NOT NULL DEFAULT 0,
                    active_elapsed_seconds REAL NOT NULL DEFAULT 0.0,
                    input_tokens INTEGER NOT NULL DEFAULT 0,
                    output_tokens INTEGER NOT NULL DEFAULT 0,
                    total_cost_usd REAL NOT NULL DEFAULT 0.0,
                    checkpoint_id TEXT DEFAULT '',
                    message_watermark_id INTEGER,
                    state_json TEXT NOT NULL,
                    error_summary TEXT DEFAULT '',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    completed_at REAL,
                    FOREIGN KEY (session_id) REFERENCES sessions(id)
                );

                CREATE INDEX IF NOT EXISTS idx_execution_runs_session_updated
                    ON execution_runs(session_id, updated_at DESC);
                CREATE INDEX IF NOT EXISTS idx_execution_runs_status
                    ON execution_runs(status);

                CREATE TABLE IF NOT EXISTS execution_transitions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    seq INTEGER NOT NULL,
                    from_status TEXT NOT NULL,
                    to_status TEXT NOT NULL,
                    from_phase TEXT DEFAULT '',
                    to_phase TEXT DEFAULT '',
                    trigger TEXT NOT NULL,
                    detail TEXT DEFAULT '',
                    created_at REAL NOT NULL,
                    FOREIGN KEY (run_id) REFERENCES execution_runs(run_id)
                );

                CREATE INDEX IF NOT EXISTS idx_execution_transitions_run_seq
                    ON execution_transitions(run_id, seq ASC);

                CREATE TABLE IF NOT EXISTS file_index (
                    rel_path TEXT PRIMARY KEY,
                    mtime_ns INTEGER NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    content_sha256 TEXT NOT NULL,
                    language TEXT NOT NULL,
                    imports_json TEXT NOT NULL,
                    relative_imports_json TEXT NOT NULL,
                    symbols_json TEXT NOT NULL,
                    references_json TEXT NOT NULL,
                    updated_at REAL NOT NULL
                );
                """
            )
            conn.commit()

    def _ensure_session_row(self, conn: sqlite3.Connection, session_id: str) -> None:
        """Ensure parent session row exists before inserting FK-bound records."""
        now = time.time()
        conn.execute(
            """
            INSERT OR IGNORE INTO sessions (id, created_at, updated_at, project_dir, provider, model, status)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (session_id, now, now, str(self.project_dir), "", "", "active"),
        )

    def create_session(
        self,
        session_id: str | None = None,
        provider: str = "",
        model: str = "",
    ) -> str:
        """Register a new session or return existing."""
        sid = session_id or f"sess_{int(time.time())}_{sqlite3.connect(':memory:').total_changes}"
        now = time.time()
        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO sessions (id, created_at, updated_at, project_dir, provider, model, status)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (sid, now, now, str(self.project_dir), str(provider), str(model), "active"),
            )
            conn.commit()
        return sid

    def save_message(
        self,
        session_id: str,
        role: str,
        content: str = "",
        tool_calls: list[ToolCall] | None = None,
        results: list[ToolResult] | None = None,
    ) -> int:
        """Persist a conversation message turn into SQLite and return row ID."""
        tc_json = ""
        if tool_calls:
            tc_dicts = [{"id": tc.id, "name": tc.name, "input": tc.input} for tc in tool_calls]
            tc_json = json.dumps(tc_dicts)

        res_json = ""
        if results:
            res_dicts = [
                {"tool_use_id": r.tool_use_id, "content": r.content, "is_error": r.is_error}
                for r in results
            ]
            res_json = json.dumps(res_dicts)

        now = time.time()
        with self._get_connection() as conn:
            self._ensure_session_row(conn, session_id)
            cursor = conn.execute(
                """
                INSERT INTO messages (session_id, role, content, tool_calls_json, results_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (session_id, role, content, tc_json, res_json, now),
            )
            conn.execute("UPDATE sessions SET updated_at = ? WHERE id = ?", (now, session_id))
            conn.commit()
            return int(cursor.lastrowid or 0)

    def get_session_messages(
        self, session_id: str, max_message_id: int | None = None
    ) -> list[dict[str, Any]]:
        """Retrieve conversation history for a session (optionally bounded by row ID)."""
        messages: list[dict[str, Any]] = []
        with self._get_connection() as conn:
            if max_message_id is not None:
                cursor = conn.execute(
                    "SELECT role, content, tool_calls_json, results_json FROM messages "
                    "WHERE session_id = ? AND id <= ? ORDER BY id ASC",
                    (session_id, max_message_id),
                )
            else:
                cursor = conn.execute(
                    "SELECT role, content, tool_calls_json, results_json FROM messages "
                    "WHERE session_id = ? ORDER BY id ASC",
                    (session_id,),
                )
            for row in cursor.fetchall():
                role = row["role"]
                content = row["content"]
                tc_json = row["tool_calls_json"]
                res_json = row["results_json"]

                msg: dict[str, Any] = {"role": role, "content": content}
                if tc_json:
                    try:
                        raw_tcs = json.loads(tc_json)
                        msg["tool_calls"] = [
                            ToolCall(id=t["id"], name=t["name"], input=t.get("input", {}))
                            for t in raw_tcs
                        ]
                    except Exception:
                        pass
                if res_json:
                    try:
                        raw_res = json.loads(res_json)
                        msg["results"] = [
                            ToolResult(
                                tool_use_id=r["tool_use_id"],
                                content=r["content"],
                                is_error=r.get("is_error", False),
                            )
                            for r in raw_res
                        ]
                    except Exception:
                        pass

                messages.append(msg)
        return messages

    def get_latest_session_id(self) -> str | None:
        """Get the ID of the most recently updated session."""
        with self._get_connection() as conn:
            cursor = conn.execute("SELECT id FROM sessions ORDER BY updated_at DESC LIMIT 1")
            row = cursor.fetchone()
            return row["id"] if row else None

    def set_memory(self, key: str, value: str) -> None:
        """Store persistent project memory."""
        now = time.time()
        with self._get_connection() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO project_memory (key, value, updated_at) VALUES (?, ?, ?)",
                (key, value, now),
            )
            conn.commit()

    def get_memory(self, key: str) -> str | None:
        """Retrieve persistent project memory value."""
        with self._get_connection() as conn:
            cursor = conn.execute("SELECT value FROM project_memory WHERE key = ?", (key,))
            row = cursor.fetchone()
            return row["value"] if row else None

    def get_all_memory(self) -> dict[str, str]:
        """Retrieve all persisted project memory key-value pairs."""
        with self._get_connection() as conn:
            cursor = conn.execute(
                "SELECT key, value FROM project_memory ORDER BY updated_at DESC, key ASC"
            )
            return {row["key"]: row["value"] for row in cursor.fetchall()}

    def get_session_record(self, session_id: str) -> SessionRecord | None:
        """Retrieve structured SessionRecord for a session ID."""
        with self._get_connection() as conn:
            cursor = conn.execute(
                "SELECT id, project_dir, provider, model, created_at, updated_at, status FROM sessions WHERE id = ?",
                (session_id,),
            )
            row = cursor.fetchone()
            if not row:
                return None
            return SessionRecord(
                id=row["id"],
                project_dir=row["project_dir"],
                provider=row["provider"],
                model=row["model"],
                created_at=row["created_at"],
                updated_at=row["updated_at"],
                status=row["status"],
            )

    def list_sessions(self, limit: int = 20) -> list[SessionRecord]:
        """List recent sessions as structured SessionRecords."""
        records: list[SessionRecord] = []
        with self._get_connection() as conn:
            cursor = conn.execute(
                "SELECT id, project_dir, provider, model, created_at, updated_at, status FROM sessions ORDER BY updated_at DESC LIMIT ?",
                (limit,),
            )
            for row in cursor.fetchall():
                records.append(
                    SessionRecord(
                        id=row["id"],
                        project_dir=row["project_dir"],
                        provider=row["provider"],
                        model=row["model"],
                        created_at=row["created_at"],
                        updated_at=row["updated_at"],
                        status=row["status"],
                    )
                )
        return records

    def save_checkpoint(
        self, checkpoint_id: str, session_id: str, description: str = ""
    ) -> None:
        """Persist a workspace checkpoint record into SQLite."""
        if not checkpoint_id:
            return
        now = time.time()
        with self._get_connection() as conn:
            self._ensure_session_row(conn, session_id)
            conn.execute(
                """
                INSERT OR REPLACE INTO checkpoints (id, session_id, description, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (checkpoint_id, session_id, description, now),
            )
            conn.commit()

    def get_checkpoint(self, checkpoint_id: str) -> CheckpointRecord | None:
        """Retrieve a checkpoint record by ID."""
        with self._get_connection() as conn:
            cursor = conn.execute(
                "SELECT id, session_id, description, created_at FROM checkpoints WHERE id = ?",
                (checkpoint_id,),
            )
            row = cursor.fetchone()
            if not row:
                return None
            return CheckpointRecord(
                id=row["id"],
                session_id=row["session_id"],
                git_ref=f"refs/coder-agent/checkpoints/{row['id']}",
                description=row["description"] or "",
                created_at=row["created_at"],
            )

    def _row_to_execution_run(self, row: sqlite3.Row) -> ExecutionRunRecord:
        return ExecutionRunRecord(
            run_id=row["run_id"],
            session_id=row["session_id"],
            parent_run_id=row["parent_run_id"] or "",
            requirement=row["requirement"],
            mode=row["mode"],
            status=row["status"],
            termination_reason=row["termination_reason"] or "",
            current_phase=row["current_phase"] or "DIRECT",
            cycle=int(row["cycle"]),
            total_iterations=int(row["total_iterations"]),
            active_elapsed_seconds=float(row["active_elapsed_seconds"]),
            input_tokens=int(row["input_tokens"]),
            output_tokens=int(row["output_tokens"]),
            total_cost_usd=float(row["total_cost_usd"]),
            checkpoint_id=row["checkpoint_id"] or "",
            message_watermark_id=row["message_watermark_id"],
            state_json=row["state_json"],
            error_summary=row["error_summary"] or "",
            created_at=float(row["created_at"]),
            updated_at=float(row["updated_at"]),
            completed_at=row["completed_at"],
        )

    def upsert_execution_run(
        self,
        record: ExecutionRunRecord,
        transition: ExecutionTransitionRecord | None = None,
    ) -> None:
        """Atomically persist an execution run snapshot and optional transition event."""
        with self._get_connection() as conn:
            self._ensure_session_row(conn, record.session_id)
            conn.execute(
                """
                INSERT INTO execution_runs (
                    run_id, session_id, parent_run_id, requirement, mode, status,
                    termination_reason, current_phase, cycle, total_iterations,
                    active_elapsed_seconds, input_tokens, output_tokens, total_cost_usd,
                    checkpoint_id, message_watermark_id, state_json, error_summary,
                    created_at, updated_at, completed_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    status = excluded.status,
                    termination_reason = excluded.termination_reason,
                    current_phase = excluded.current_phase,
                    cycle = excluded.cycle,
                    total_iterations = excluded.total_iterations,
                    active_elapsed_seconds = excluded.active_elapsed_seconds,
                    input_tokens = excluded.input_tokens,
                    output_tokens = excluded.output_tokens,
                    total_cost_usd = excluded.total_cost_usd,
                    checkpoint_id = excluded.checkpoint_id,
                    message_watermark_id = excluded.message_watermark_id,
                    state_json = excluded.state_json,
                    error_summary = excluded.error_summary,
                    updated_at = excluded.updated_at,
                    completed_at = excluded.completed_at
                """,
                (
                    record.run_id,
                    record.session_id,
                    record.parent_run_id,
                    record.requirement,
                    record.mode,
                    record.status,
                    record.termination_reason,
                    record.current_phase,
                    record.cycle,
                    record.total_iterations,
                    record.active_elapsed_seconds,
                    record.input_tokens,
                    record.output_tokens,
                    record.total_cost_usd,
                    record.checkpoint_id,
                    record.message_watermark_id,
                    record.state_json,
                    record.error_summary,
                    record.created_at,
                    record.updated_at,
                    record.completed_at,
                ),
            )
            if transition is not None:
                conn.execute(
                    """
                    INSERT INTO execution_transitions (
                        run_id, seq, from_status, to_status, from_phase, to_phase,
                        trigger, detail, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        transition.run_id,
                        transition.seq,
                        transition.from_status,
                        transition.to_status,
                        transition.from_phase,
                        transition.to_phase,
                        transition.trigger,
                        transition.detail,
                        transition.created_at,
                    ),
                )
            conn.execute(
                "UPDATE sessions SET updated_at = ? WHERE id = ?",
                (record.updated_at, record.session_id),
            )
            conn.commit()

    def append_transition(self, transition: ExecutionTransitionRecord) -> None:
        """Append a state transition audit event."""
        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT INTO execution_transitions (
                    run_id, seq, from_status, to_status, from_phase, to_phase,
                    trigger, detail, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    transition.run_id,
                    transition.seq,
                    transition.from_status,
                    transition.to_status,
                    transition.from_phase,
                    transition.to_phase,
                    transition.trigger,
                    transition.detail,
                    transition.created_at,
                ),
            )
            conn.commit()

    def get_execution_run(self, run_id: str) -> ExecutionRunRecord | None:
        """Fetch an execution run record by run_id."""
        with self._get_connection() as conn:
            cursor = conn.execute(
                "SELECT * FROM execution_runs WHERE run_id = ?",
                (run_id,),
            )
            row = cursor.fetchone()
            return self._row_to_execution_run(row) if row else None

    def list_execution_runs(
        self, session_id: str | None = None, limit: int = 20
    ) -> list[ExecutionRunRecord]:
        """List execution runs optionally scoped to a session."""
        with self._get_connection() as conn:
            if session_id:
                cursor = conn.execute(
                    "SELECT * FROM execution_runs WHERE session_id = ? ORDER BY updated_at DESC LIMIT ?",
                    (session_id, limit),
                )
            else:
                cursor = conn.execute(
                    "SELECT * FROM execution_runs ORDER BY updated_at DESC LIMIT ?",
                    (limit,),
                )
            return [self._row_to_execution_run(r) for r in cursor.fetchall()]

    def get_execution_transitions(self, run_id: str) -> list[ExecutionTransitionRecord]:
        """Fetch ordered transition audit events for a run."""
        with self._get_connection() as conn:
            cursor = conn.execute(
                "SELECT * FROM execution_transitions WHERE run_id = ? ORDER BY seq ASC, id ASC",
                (run_id,),
            )
            return [
                ExecutionTransitionRecord(
                    id=row["id"],
                    run_id=row["run_id"],
                    seq=int(row["seq"]),
                    from_status=row["from_status"],
                    to_status=row["to_status"],
                    from_phase=row["from_phase"] or "",
                    to_phase=row["to_phase"] or "",
                    trigger=row["trigger"],
                    detail=row["detail"] or "",
                    created_at=float(row["created_at"]),
                )
                for row in cursor.fetchall()
            ]

    def get_latest_resumable_run(
        self, session_id: str | None = None
    ) -> ExecutionRunRecord | None:
        """Return the most recent PAUSED or interrupted in-flight run."""
        resumable_statuses = ("paused", "initializing", "running", "cancelling", "recovering")
        placeholders = ",".join("?" for _ in resumable_statuses)
        with self._get_connection() as conn:
            if session_id:
                cursor = conn.execute(
                    f"SELECT * FROM execution_runs WHERE session_id = ? AND status IN ({placeholders}) "
                    "ORDER BY updated_at DESC LIMIT 1",
                    (session_id, *resumable_statuses),
                )
            else:
                cursor = conn.execute(
                    f"SELECT * FROM execution_runs WHERE status IN ({placeholders}) "
                    "ORDER BY updated_at DESC LIMIT 1",
                    resumable_statuses,
                )
            row = cursor.fetchone()
            return self._row_to_execution_run(row) if row else None

    # --- Incremental File Index Persistence ---

    def load_file_index(self) -> dict[str, FileIndexRecord]:
        """Load all incrementally indexed files keyed by normalized relative path."""
        out: dict[str, FileIndexRecord] = {}
        with self._get_connection() as conn:
            cursor = conn.execute("SELECT * FROM file_index")
            for row in cursor.fetchall():
                try:
                    imports = json.loads(row["imports_json"] or "[]")
                    relative_imports = json.loads(row["relative_imports_json"] or "[]")
                    symbols = json.loads(row["symbols_json"] or "[]")
                    references = json.loads(row["references_json"] or "[]")
                except json.JSONDecodeError:
                    imports, relative_imports, symbols, references = [], [], [], []
                out[row["rel_path"]] = FileIndexRecord(
                    rel_path=row["rel_path"],
                    mtime_ns=int(row["mtime_ns"]),
                    size_bytes=int(row["size_bytes"]),
                    content_sha256=row["content_sha256"],
                    language=row["language"],
                    imports=imports,
                    relative_imports=relative_imports,
                    symbols=symbols,
                    references=references,
                    updated_at=float(row["updated_at"]),
                )
        return out

    def upsert_file_index_batch(self, records: list[FileIndexRecord]) -> None:
        """Insert or update incremental file index records atomically."""
        if not records:
            return
        with self._get_connection() as conn:
            conn.executemany(
                """
                INSERT INTO file_index (
                    rel_path, mtime_ns, size_bytes, content_sha256, language,
                    imports_json, relative_imports_json, symbols_json, references_json, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(rel_path) DO UPDATE SET
                    mtime_ns=excluded.mtime_ns,
                    size_bytes=excluded.size_bytes,
                    content_sha256=excluded.content_sha256,
                    language=excluded.language,
                    imports_json=excluded.imports_json,
                    relative_imports_json=excluded.relative_imports_json,
                    symbols_json=excluded.symbols_json,
                    references_json=excluded.references_json,
                    updated_at=excluded.updated_at
                """,
                [
                    (
                        r.rel_path,
                        r.mtime_ns,
                        r.size_bytes,
                        r.content_sha256,
                        r.language,
                        json.dumps(r.imports),
                        json.dumps(r.relative_imports),
                        json.dumps(r.symbols),
                        json.dumps(r.references),
                        r.updated_at,
                    )
                    for r in records
                ],
            )
            conn.commit()

    def delete_file_index_paths(self, rel_paths: list[str]) -> None:
        """Delete removed files from the incremental index."""
        if not rel_paths:
            return
        with self._get_connection() as conn:
            conn.executemany(
                "DELETE FROM file_index WHERE rel_path = ?",
                [(p,) for p in rel_paths],
            )
            conn.commit()
