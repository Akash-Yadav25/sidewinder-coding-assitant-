"""Dataclass and record abstractions for SQLite session storage."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class SessionRecord:
    """Represents a session stored in SQLite."""

    id: str
    project_dir: str
    provider: str
    model: str
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    status: str = "active"


@dataclass
class MessageRecord:
    """Represents a persisted message turn."""

    session_id: str
    role: str
    content: str
    id: int | None = None
    token_count: int = 0
    created_at: float = field(default_factory=time.time)


@dataclass
class ToolCallRecord:
    """Represents a persisted tool invocation and its execution result."""

    id: str
    tool_name: str
    inputs_json: str
    output_text: str
    message_id: int | None = None
    is_error: bool = False
    duration_ms: float = 0.0


@dataclass
class CheckpointRecord:
    """Represents a git or shadow workspace checkpoint record."""

    id: str
    session_id: str
    git_ref: str
    description: str = ""
    created_at: float = field(default_factory=time.time)


@dataclass
class ProjectMemoryRecord:
    """Represents project-level persistent key-value memory."""

    project_dir: str
    key: str
    value: str
    updated_at: float = field(default_factory=time.time)


@dataclass
class ExecutionRunRecord:
    """Represents a persisted execution run snapshot in SQLite."""

    run_id: str
    session_id: str
    requirement: str
    mode: str  # "direct" | "pav"
    status: str
    state_json: str
    parent_run_id: str = ""
    termination_reason: str = ""
    current_phase: str = "DIRECT"
    cycle: int = 0
    total_iterations: int = 0
    active_elapsed_seconds: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    total_cost_usd: float = 0.0
    checkpoint_id: str = ""
    message_watermark_id: int | None = None
    error_summary: str = ""
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    completed_at: float | None = None


@dataclass
class ExecutionTransitionRecord:
    """Represents an append-only execution state transition audit event."""

    run_id: str
    seq: int
    from_status: str
    to_status: str
    trigger: str
    from_phase: str = ""
    to_phase: str = ""
    detail: str = ""
    id: int | None = None
    created_at: float = field(default_factory=time.time)


@dataclass
class FileIndexRecord:
    """Incremental cached AST/symbol index entry for a tracked workspace file."""

    rel_path: str
    mtime_ns: int
    size_bytes: int
    content_sha256: str
    language: str
    imports: list[str] = field(default_factory=list)
    relative_imports: list[list[Any]] = field(default_factory=list)
    symbols: list[dict[str, Any]] = field(default_factory=list)
    references: list[str] = field(default_factory=list)
    updated_at: float = field(default_factory=time.time)
