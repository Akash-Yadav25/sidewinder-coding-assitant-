"""Core data models and type definitions for Coder Agent."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class AgentPhase(str, Enum):
    """Phases of the Plan->Act->Validate reasoning loop."""

    PLAN = "PLAN"
    ACT = "ACT"
    VALIDATE = "VALIDATE"
    DIAGNOSE = "DIAGNOSE"


class ExecutionStatus(str, Enum):
    """Lifecycle and termination states of a single agent execution run."""

    CREATED = "created"
    INITIALIZING = "initializing"
    RUNNING = "running"
    PAUSED = "paused"
    CANCELLING = "cancelling"
    RECOVERING = "recovering"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    TIMED_OUT = "timed_out"
    BUDGET_EXCEEDED = "budget_exceeded"
    LOOP_DETECTED = "loop_detected"

    @property
    def is_terminal(self) -> bool:
        """Return True if this state represents a finished, immutable run."""
        return self in {
            ExecutionStatus.COMPLETED,
            ExecutionStatus.FAILED,
            ExecutionStatus.CANCELLED,
            ExecutionStatus.TIMED_OUT,
            ExecutionStatus.BUDGET_EXCEEDED,
            ExecutionStatus.LOOP_DETECTED,
        }

    @property
    def is_resumable(self) -> bool:
        """Return True if a run in this state can be resumed or recovered."""
        return self in {
            ExecutionStatus.PAUSED,
            ExecutionStatus.INITIALIZING,
            ExecutionStatus.RUNNING,
            ExecutionStatus.CANCELLING,
            ExecutionStatus.RECOVERING,
        }


class TerminationReason(str, Enum):
    """Structured reason explaining why a run paused, failed, or terminated."""

    SUCCESS = "success"
    MAX_ITERATIONS = "max_iterations"
    MAX_REPLAN_CYCLES = "max_replan_cycles"
    EXECUTION_TIMEOUT = "execution_timeout"
    TOKEN_BUDGET_EXCEEDED = "token_budget_exceeded"
    COST_BUDGET_EXCEEDED = "cost_budget_exceeded"
    REPEATED_TOOL_LOOP = "repeated_tool_loop"
    USER_CANCELLED = "user_cancelled"
    USER_PAUSED = "user_paused"
    UNEXPECTED_EXCEPTION = "unexpected_exception"
    VERIFICATION_FAILED = "verification_failed"
    CRASH_RECOVERY = "crash_recovery"


@dataclass
class ValidationCheck:
    """Result of a single validation check."""

    name: str
    passed: bool
    output: str = ""
    is_critical: bool = True


@dataclass
class ToolCall:
    """A tool call requested by the LLM."""

    id: str
    name: str
    input: dict[str, Any] = field(default_factory=dict)


@dataclass
class TokenUsage:
    """Token usage tracking across turns."""

    input_tokens: int = 0
    output_tokens: int = 0

    def add(self, other: TokenUsage) -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens


@dataclass
class Message:
    """Normalized provider-agnostic representation of an LLM turn."""

    role: str  # "user" | "assistant" | "system"
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    stop_reason: str = "end_turn"  # "end_turn" | "tool_use" | "max_tokens"
    usage: TokenUsage = field(default_factory=TokenUsage)


@dataclass
class ToolResult:
    """Result returned by tool execution."""

    tool_use_id: str
    content: str
    is_error: bool = False
    metadata: dict[str, Any] = field(default_factory=dict, compare=False)


@dataclass
class ToolDefinition:
    """Provider-agnostic tool definition."""

    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema specification


@dataclass
class AgentResult:
    """Summary of the execution of an agent task."""

    success: bool
    summary: str
    files_modified: list[str] = field(default_factory=list)
    files_created: list[str] = field(default_factory=list)
    files_deleted: list[str] = field(default_factory=list)
    commands_run: list[dict[str, Any]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    total_tokens: TokenUsage = field(default_factory=TokenUsage)
    checkpoint_id: str = ""
    total_cost: float = 0.0
    plan_text: str = ""
    validation_checks: list[ValidationCheck] = field(default_factory=list)
    replan_count: int = 0
    phase_history: list[str] = field(default_factory=list)
    complexity: str = "simple"
    run_id: str = ""
    termination_status: str = ""
    termination_reason: str = ""
    elapsed_seconds: float = 0.0
    total_iterations: int = 0
    resumed_from_run_id: str = ""
