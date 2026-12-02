"""Dedicated execution-state machine, budget monitoring, loop detection, and recovery."""

from __future__ import annotations

import hashlib
import json
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable

from coder_agent.providers.cost import calculate_cost
from coder_agent.storage.models import ExecutionRunRecord, ExecutionTransitionRecord
from coder_agent.types import (
    AgentPhase,
    AgentResult,
    ExecutionStatus,
    TerminationReason,
    TokenUsage,
    ToolCall,
    ToolDefinition,
    ToolResult,
    ValidationCheck,
)

if TYPE_CHECKING:
    from coder_agent.config import Config
    from coder_agent.storage.db import SessionStore


class InvalidStateTransitionError(ValueError):
    """Raised when an illegal execution state transition is attempted."""


ALLOWED_TRANSITIONS: dict[ExecutionStatus, set[ExecutionStatus]] = {
    ExecutionStatus.CREATED: {
        ExecutionStatus.INITIALIZING,
        ExecutionStatus.FAILED,
    },
    ExecutionStatus.INITIALIZING: {
        ExecutionStatus.RUNNING,
        ExecutionStatus.CANCELLING,
        ExecutionStatus.PAUSED,
        ExecutionStatus.RECOVERING,
        ExecutionStatus.FAILED,
    },
    ExecutionStatus.RUNNING: {
        ExecutionStatus.RUNNING,  # Phase / cycle advancement inside active run
        ExecutionStatus.PAUSED,
        ExecutionStatus.CANCELLING,
        ExecutionStatus.RECOVERING,
        ExecutionStatus.COMPLETED,
        ExecutionStatus.TIMED_OUT,
        ExecutionStatus.BUDGET_EXCEEDED,
        ExecutionStatus.LOOP_DETECTED,
        ExecutionStatus.FAILED,
    },
    ExecutionStatus.PAUSED: {
        ExecutionStatus.RECOVERING,
        ExecutionStatus.CANCELLED,
    },
    ExecutionStatus.RECOVERING: {
        ExecutionStatus.RUNNING,
        ExecutionStatus.CANCELLED,
        ExecutionStatus.FAILED,
    },
    ExecutionStatus.CANCELLING: {
        ExecutionStatus.CANCELLED,
        ExecutionStatus.RECOVERING,
        ExecutionStatus.FAILED,
    },
    ExecutionStatus.COMPLETED: set(),
    ExecutionStatus.FAILED: set(),
    ExecutionStatus.CANCELLED: set(),
    ExecutionStatus.TIMED_OUT: set(),
    ExecutionStatus.BUDGET_EXCEEDED: set(),
    ExecutionStatus.LOOP_DETECTED: set(),
}

_STALE_IN_FLIGHT_STATUSES = {
    ExecutionStatus.INITIALIZING,
    ExecutionStatus.RUNNING,
    ExecutionStatus.CANCELLING,
    ExecutionStatus.RECOVERING,
}

_MUTATING_TOOLS = {"write_file", "edit_file", "delete_file"}
_VERIFICATION_TOOLS = {"run_tests", "verify_output", "run_linter"}
_READ_ONLY_TOOLS = {
    "read_file",
    "list_directory",
    "search_code",
    "git_diff",
    "inspect_dependencies",
}


@dataclass
class StopDirective:
    """Decision returned by execution guardrails when a run must stop or pause."""

    should_stop: bool
    target_status: ExecutionStatus | None = None
    reason: TerminationReason | None = None
    message: str = ""


class ExecutionControl:
    """Thread-safe cooperative pause and cancellation signal shared across components."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._pause_event = threading.Event()
        self._cancel_reason = ""
        self._pause_reason = ""

    def request_cancel(self, reason: str = "User cancelled") -> None:
        """Signal cooperative cancellation immediately."""
        with self._lock:
            self._cancel_reason = reason
            self._cancel_event.set()
            # Cancel supersedes pause so waiting operations wake up immediately
            self._pause_event.clear()

    def request_pause(self, reason: str = "User paused") -> None:
        """Signal cooperative pause at the next safe turn or tool boundary."""
        with self._lock:
            if not self._cancel_event.is_set():
                self._pause_reason = reason
                self._pause_event.set()

    def clear_pause(self) -> None:
        """Clear pending pause signal upon resumption."""
        with self._lock:
            self._pause_reason = ""
            self._pause_event.clear()

    def reset(self) -> None:
        """Clear both pause and cancel flags for a fresh run."""
        with self._lock:
            self._cancel_reason = ""
            self._pause_reason = ""
            self._cancel_event.clear()
            self._pause_event.clear()

    def is_cancelled(self) -> bool:
        return self._cancel_event.is_set()

    def is_paused(self) -> bool:
        return self._pause_event.is_set() and not self._cancel_event.is_set()

    def should_interrupt(self) -> bool:
        return self._cancel_event.is_set() or self._pause_event.is_set()

    @property
    def cancel_reason(self) -> str:
        with self._lock:
            return self._cancel_reason

    @property
    def pause_reason(self) -> str:
        with self._lock:
            return self._pause_reason

    def wait_interruptible(
        self,
        seconds: float,
        remaining_budget_fn: Callable[[], float | None] | None = None,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> bool:
        """Sleep up to ``seconds``, waking early on cancel, pause, or execution timeout.

        Returns True if woken early due to interruption or timeout.
        """
        if seconds <= 0:
            return self.should_interrupt()

        deadline = clock_fn() + seconds
        while True:
            if self.should_interrupt():
                return True
            if remaining_budget_fn is not None:
                rem = remaining_budget_fn()
                if rem is not None and rem <= 0:
                    return True
                step_limit = min(0.1, seconds if rem is None else max(0.01, rem))
            else:
                step_limit = 0.1

            now = clock_fn()
            left = deadline - now
            if left <= 0:
                return self.should_interrupt()

            self._cancel_event.wait(timeout=min(left, step_limit))


@dataclass
class ExecutionState:
    """Serializable execution snapshot for a single coding run."""

    run_id: str
    session_id: str
    requirement: str
    mode: str = "direct"  # "direct" | "pav"
    parent_run_id: str = ""
    complexity: str = "simple"
    status: ExecutionStatus = ExecutionStatus.CREATED
    termination_reason: str = ""
    current_phase: str = "DIRECT"  # "DIRECT" | "PLAN" | "ACT" | "VALIDATE" | "DIAGNOSE"
    cycle: int = 0
    transition_seq: int = 0

    # Budgets & timing
    total_iterations: int = 0
    phase_iterations: int = 0
    active_elapsed_seconds: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    total_cost_usd: float = 0.0

    # Artifacts & side effects
    checkpoint_id: str = ""
    plan_text: str = ""
    phase_history: list[str] = field(default_factory=list)
    validation_checks: list[ValidationCheck] = field(default_factory=list)
    files_created: list[str] = field(default_factory=list)
    files_modified: list[str] = field(default_factory=list)
    files_deleted: list[str] = field(default_factory=list)
    commands_run: list[dict[str, Any]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    last_summary: str = ""
    last_error_traceback: str = ""

    # Progress & loop tracking
    mutation_epoch: int = 0
    verified_after_last_mutation: bool = False
    latest_verification_passed: bool | None = None
    partial_tests_only_after_last_mutation: bool = False
    tool_history_window: list[dict[str, Any]] = field(default_factory=list)
    warned_budgets: list[str] = field(default_factory=list)

    # Recovery watermark
    message_watermark_id: int | None = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    completed_at: float | None = None

    def to_json(self) -> str:
        """Serialize run state into a compact JSON string."""
        payload = {
            "run_id": self.run_id,
            "session_id": self.session_id,
            "requirement": self.requirement,
            "mode": self.mode,
            "parent_run_id": self.parent_run_id,
            "complexity": self.complexity,
            "status": self.status.value,
            "termination_reason": self.termination_reason,
            "current_phase": self.current_phase,
            "cycle": self.cycle,
            "transition_seq": self.transition_seq,
            "total_iterations": self.total_iterations,
            "phase_iterations": self.phase_iterations,
            "active_elapsed_seconds": self.active_elapsed_seconds,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_cost_usd": self.total_cost_usd,
            "checkpoint_id": self.checkpoint_id,
            "plan_text": self.plan_text,
            "phase_history": list(self.phase_history),
            "validation_checks": [
                {
                    "name": vc.name,
                    "passed": vc.passed,
                    "output": vc.output,
                    "is_critical": vc.is_critical,
                }
                for vc in self.validation_checks
            ],
            "files_created": list(self.files_created),
            "files_modified": list(self.files_modified),
            "files_deleted": list(self.files_deleted),
            "commands_run": list(self.commands_run),
            "errors": list(self.errors),
            "last_summary": self.last_summary,
            "last_error_traceback": self.last_error_traceback,
            "mutation_epoch": self.mutation_epoch,
            "verified_after_last_mutation": self.verified_after_last_mutation,
            "latest_verification_passed": self.latest_verification_passed,
            "partial_tests_only_after_last_mutation": self.partial_tests_only_after_last_mutation,
            "tool_history_window": list(self.tool_history_window[-40:]),
            "warned_budgets": list(self.warned_budgets),
            "message_watermark_id": self.message_watermark_id,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "completed_at": self.completed_at,
        }
        return json.dumps(payload)

    @classmethod
    def from_json(cls, raw: str) -> ExecutionState:
        """Rehydrate an ExecutionState snapshot from JSON."""
        data = json.loads(raw)
        checks = [
            ValidationCheck(
                name=vc.get("name", ""),
                passed=bool(vc.get("passed", False)),
                output=vc.get("output", ""),
                is_critical=bool(vc.get("is_critical", True)),
            )
            for vc in data.get("validation_checks", [])
        ]
        return cls(
            run_id=data["run_id"],
            session_id=data["session_id"],
            requirement=data["requirement"],
            mode=data.get("mode", "direct"),
            parent_run_id=data.get("parent_run_id", ""),
            complexity=data.get("complexity", "simple"),
            status=ExecutionStatus(data.get("status", ExecutionStatus.CREATED.value)),
            termination_reason=data.get("termination_reason", ""),
            current_phase=data.get("current_phase", "DIRECT"),
            cycle=int(data.get("cycle", 0)),
            transition_seq=int(data.get("transition_seq", 0)),
            total_iterations=int(data.get("total_iterations", 0)),
            phase_iterations=int(data.get("phase_iterations", 0)),
            active_elapsed_seconds=float(data.get("active_elapsed_seconds", 0.0)),
            input_tokens=int(data.get("input_tokens", 0)),
            output_tokens=int(data.get("output_tokens", 0)),
            total_cost_usd=float(data.get("total_cost_usd", 0.0)),
            checkpoint_id=data.get("checkpoint_id", ""),
            plan_text=data.get("plan_text", ""),
            phase_history=list(data.get("phase_history", [])),
            validation_checks=checks,
            files_created=list(data.get("files_created", [])),
            files_modified=list(data.get("files_modified", [])),
            files_deleted=list(data.get("files_deleted", [])),
            commands_run=list(data.get("commands_run", [])),
            errors=list(data.get("errors", [])),
            last_summary=data.get("last_summary", ""),
            last_error_traceback=data.get("last_error_traceback", ""),
            mutation_epoch=int(data.get("mutation_epoch", 0)),
            verified_after_last_mutation=bool(data.get("verified_after_last_mutation", False)),
            latest_verification_passed=data.get("latest_verification_passed"),
            partial_tests_only_after_last_mutation=bool(
                data.get("partial_tests_only_after_last_mutation", False)
            ),
            tool_history_window=list(data.get("tool_history_window", [])),
            warned_budgets=list(data.get("warned_budgets", [])),
            message_watermark_id=data.get("message_watermark_id"),
            created_at=float(data.get("created_at", time.time())),
            updated_at=float(data.get("updated_at", time.time())),
            completed_at=data.get("completed_at"),
        )


class BudgetMonitor:
    """Monitors iteration limits, active runtime (excluding pauses), tokens, and USD spend."""

    def __init__(
        self,
        state: ExecutionState,
        config: Config,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.state = state
        self.config = config
        self._clock = clock_fn
        self._segment_start_mono: float | None = None

    def start_segment(self) -> None:
        """Begin or resume an active execution timing segment."""
        if self._segment_start_mono is None:
            self._segment_start_mono = self._clock()

    def flush_segment(self) -> float:
        """Flush active runtime since segment start into persistent state."""
        if self._segment_start_mono is not None:
            now = self._clock()
            delta = max(0.0, now - self._segment_start_mono)
            self.state.active_elapsed_seconds += delta
            self._segment_start_mono = now
        return self.state.active_elapsed_seconds

    def pause_segment(self) -> float:
        """Stop timing active execution so PAUSED intervals do not count toward timeouts."""
        elapsed = self.flush_segment()
        self._segment_start_mono = None
        return elapsed

    def current_active_elapsed(self) -> float:
        """Return total active runtime seconds including the current running segment."""
        base = self.state.active_elapsed_seconds
        if self._segment_start_mono is not None:
            base += max(0.0, self._clock() - self._segment_start_mono)
        return base

    def remaining_seconds(self) -> float | None:
        """Return remaining execution seconds, or None if unlimited."""
        limit = getattr(self.config, "max_execution_seconds", None)
        if limit is None:
            return None
        return max(0.0, float(limit) - self.current_active_elapsed())

    def _maybe_warn(self, key: str, current: float, limit: float, is_currency: bool = False) -> str | None:
        ratio = getattr(self.config, "budget_warning_ratio", 0.8)
        if limit > 0 and key not in self.state.warned_budgets and (current / limit) >= ratio:
            self.state.warned_budgets.append(key)
            if is_currency:
                return f"Approaching {key} budget (${current:.4f}/${limit:.4f})."
            if isinstance(current, float) and not current.is_integer():
                return f"Approaching {key} budget ({current:.1f}/{limit:.1f})."
            return f"Approaching {key} budget ({int(current):,}/{int(limit):,})."
        return None

    def check_before_turn(self) -> tuple[StopDirective, list[str]]:
        """Verify global iterations and active time budget before starting an LLM turn."""
        warnings: list[str] = []

        max_iter = getattr(self.config, "max_iterations", 40)
        if self.state.total_iterations >= max_iter:
            return (
                StopDirective(
                    should_stop=True,
                    target_status=ExecutionStatus.FAILED,
                    reason=TerminationReason.MAX_ITERATIONS,
                    message=f"Exceeded maximum limit of {max_iter} iterations.",
                ),
                warnings,
            )

        if max_iter > 2:
            warn = self._maybe_warn("iterations", self.state.total_iterations, max_iter)
            if warn:
                warnings.append(warn)

        time_directive = self.check_time_limit()
        if time_directive.should_stop:
            return time_directive, warnings

        max_sec = getattr(self.config, "max_execution_seconds", None)
        if max_sec is not None and max_sec > 0:
            warn = self._maybe_warn("time", self.current_active_elapsed(), max_sec)
            if warn:
                warnings.append(warn)

        return StopDirective(should_stop=False), warnings

    def check_time_limit(self) -> StopDirective:
        """Check whether active wall-clock time has been exhausted."""
        max_sec = getattr(self.config, "max_execution_seconds", None)
        if max_sec is not None:
            elapsed = self.current_active_elapsed()
            if elapsed >= float(max_sec):
                return StopDirective(
                    should_stop=True,
                    target_status=ExecutionStatus.TIMED_OUT,
                    reason=TerminationReason.EXECUTION_TIMEOUT,
                    message=f"Execution timed out after {elapsed:.1f}s (limit: {float(max_sec):.1f}s).",
                )
        return StopDirective(should_stop=False)

    def record_usage_and_check(self, usage: TokenUsage) -> tuple[StopDirective, list[str]]:
        """Accumulate LLM turn tokens & USD cost and check budget thresholds."""
        warnings: list[str] = []
        self.state.input_tokens += usage.input_tokens
        self.state.output_tokens += usage.output_tokens

        turn_cost = calculate_cost(self.config.provider, self.config.model, usage)
        self.state.total_cost_usd += turn_cost

        total_tokens = self.state.input_tokens + self.state.output_tokens
        max_run_tokens = getattr(self.config, "max_run_tokens", None)
        if max_run_tokens is not None:
            if total_tokens >= max_run_tokens:
                return (
                    StopDirective(
                        should_stop=True,
                        target_status=ExecutionStatus.BUDGET_EXCEEDED,
                        reason=TerminationReason.TOKEN_BUDGET_EXCEEDED,
                        message=(
                            f"Run token budget exceeded: {total_tokens:,} >= {max_run_tokens:,} tokens."
                        ),
                    ),
                    warnings,
                )
            warn = self._maybe_warn("tokens", total_tokens, max_run_tokens)
            if warn:
                warnings.append(warn)

        max_cost = getattr(self.config, "max_cost_usd", None)
        if max_cost is not None:
            if self.state.total_cost_usd >= max_cost:
                return (
                    StopDirective(
                        should_stop=True,
                        target_status=ExecutionStatus.BUDGET_EXCEEDED,
                        reason=TerminationReason.COST_BUDGET_EXCEEDED,
                        message=(
                            f"Monetary budget exceeded: ${self.state.total_cost_usd:.4f} >= ${max_cost:.4f}."
                        ),
                    ),
                    warnings,
                )
            warn = self._maybe_warn("cost", self.state.total_cost_usd, max_cost, is_currency=True)
            if warn:
                warnings.append(warn)

        return StopDirective(should_stop=False), warnings


class LoopDetector:
    """Detects identical and alternating repeated tool-call loops without edit->retest false positives."""

    def __init__(self, state: ExecutionState, config: Config) -> None:
        self.state = state
        self.config = config

    @staticmethod
    def fingerprint(tool_call: ToolCall) -> str:
        """Compute canonical hash of tool name and arguments."""
        try:
            args_str = json.dumps(tool_call.input or {}, sort_keys=True, default=str)
        except Exception:
            args_str = repr(tool_call.input)
        raw = f"{tool_call.name}:{args_str}".encode("utf-8", errors="replace")
        return hashlib.sha256(raw).hexdigest()[:16]

    def _epoch_entries(self) -> list[dict[str, Any]]:
        epoch = self.state.mutation_epoch
        return [e for e in self.state.tool_history_window if e.get("epoch") == epoch]

    def evaluate_next_call(self, tool_call: ToolCall) -> tuple[str, str | None]:
        """Evaluate whether executing ``tool_call`` constitutes a repeat or alternating cycle.

        Returns ``(action, detail)`` where action is one of:
          - ``"ok"``: Normal execution
          - ``"warn"``: Tier 1 threshold reached; allow execution and inject corrective guidance
          - ``"abort"``: Tier 2 threshold reached; stop execution as LOOP_DETECTED
        """
        fp = self.fingerprint(tool_call)
        entries = self._epoch_entries()

        warn_thresh = max(2, int(getattr(self.config, "repeat_tool_warn_threshold", 2)))
        abort_thresh = max(warn_thresh + 1, int(getattr(self.config, "repeat_tool_abort_threshold", 4)))

        same_count = sum(1 for e in entries if e.get("fp") == fp)
        projected = same_count + 1

        if projected >= abort_thresh:
            return (
                "abort",
                f"Repeated tool call '{tool_call.name}' with identical inputs {projected} times "
                f"without workspace progress (mutation_epoch={self.state.mutation_epoch}).",
            )

        # Check A -> B -> A -> B alternating cycle within same mutation_epoch
        fps = [e.get("fp") for e in entries]
        cycle_abort_len = max(4, (abort_thresh - 1) * 2)
        if len(fps) >= 3 and fps[-1] != fp and fps[-2] == fp and fps[-3] == fps[-1]:
            # Count consecutive A-B pairs ending at the projected call
            pair_a, pair_b = fps[-1], fp
            alt_len = 1  # including current fp
            for idx in range(len(fps) - 1, -1, -1):
                expected = pair_a if (alt_len % 2 == 1) else pair_b
                if fps[idx] == expected:
                    alt_len += 1
                else:
                    break
            if alt_len >= cycle_abort_len:
                return (
                    "abort",
                    f"Alternating repeated tool loop detected involving '{tool_call.name}' "
                    f"({alt_len} alternating calls without workspace changes).",
                )
            if alt_len >= 4:
                return (
                    "warn",
                    f"Possible alternating loop detected involving '{tool_call.name}'. "
                    "Synthesize findings or change strategy instead of repeating.",
                )

        if projected >= warn_thresh:
            return (
                "warn",
                f"Tool '{tool_call.name}' has already been called with identical arguments "
                f"in this state (attempt {projected}/{abort_thresh - 1}). "
                "Adjust arguments, inspect previous output, or try a different approach.",
            )

        return ("ok", None)

    def record_outcome(
        self,
        tool_call: ToolCall,
        is_error: bool,
        *,
        test_scope: str | None = None,
    ) -> None:
        """Record tool invocation and advance mutation_epoch on successful workspace edits."""
        fp = self.fingerprint(tool_call)
        self.state.tool_history_window.append(
            {
                "epoch": self.state.mutation_epoch,
                "fp": fp,
                "name": tool_call.name,
                "is_error": is_error,
            }
        )
        # Keep bounded window
        if len(self.state.tool_history_window) > 40:
            self.state.tool_history_window = self.state.tool_history_window[-40:]

        if tool_call.name in _MUTATING_TOOLS and not is_error:
            self.state.mutation_epoch += 1
            self.state.verified_after_last_mutation = False
            self.state.latest_verification_passed = None
            self.state.partial_tests_only_after_last_mutation = False
        elif tool_call.name in _VERIFICATION_TOOLS:
            self.state.verified_after_last_mutation = True
            self.state.latest_verification_passed = not is_error
            if tool_call.name == "run_tests" and not is_error and test_scope is not None:
                if test_scope == "full":
                    self.state.partial_tests_only_after_last_mutation = False
                elif test_scope in ("impacted", "targeted"):
                    self.state.partial_tests_only_after_last_mutation = True


class ToolPhasePolicy:
    """Restricts tool availability based on current PAV phase when enforced."""

    @staticmethod
    def allowed_tools_for_phase(phase: str, enforce: bool = True) -> set[str] | None:
        """Return allowed tool name set for ``phase``, or None if unrestricted."""
        if not enforce:
            return None
        upper = phase.upper()
        if upper in (AgentPhase.PLAN.value, AgentPhase.DIAGNOSE.value):
            return set(_READ_ONLY_TOOLS)
        if upper == AgentPhase.VALIDATE.value:
            return set(_READ_ONLY_TOOLS) | set(_VERIFICATION_TOOLS) | {"run_command"}
        return None  # DIRECT or ACT permits all tools

    @staticmethod
    def filter_definitions(
        definitions: list[ToolDefinition], phase: str, enforce: bool = True
    ) -> list[ToolDefinition]:
        """Filter tool definitions exposed to the LLM for the current phase."""
        allowed = ToolPhasePolicy.allowed_tools_for_phase(phase, enforce=enforce)
        if allowed is None:
            return definitions
        return [d for d in definitions if d.name in allowed]


class CompletionEvaluator:
    """Evaluates whether an execution run satisfies structural and verification completion criteria."""

    @staticmethod
    def evaluate(
        state: ExecutionState,
        config: Config,
        self_review_fn: Callable[[AgentResult], list[str]],
        validation_checks: list[ValidationCheck] | None = None,
    ) -> tuple[bool, list[str], TerminationReason | None]:
        """Evaluate completion criteria.

        Returns ``(passed, feedback_errors, failure_reason)``.
        """
        errors: list[str] = []
        policy = getattr(config, "completion_policy", "standard").lower()

        # 1. Cumulative structural self-review (AST & sanity checks across all edited/created files)
        cumulative_result = AgentResult(
            success=True,
            summary="",
            files_modified=list(state.files_modified),
            files_created=list(state.files_created),
            files_deleted=list(state.files_deleted),
        )
        review_errors = self_review_fn(cumulative_result)
        if review_errors:
            errors.extend(review_errors)

        # 2. Observed verification failure check (blocks false [PASS] over failed test/verify runs)
        has_mutations = bool(state.files_modified or state.files_created or state.files_deleted)
        if has_mutations and state.latest_verification_passed is False:
            errors.append(
                "Completion rejected: the most recent verification tool execution after file edits failed. "
                "Resolve the failure and re-run verification before concluding."
            )

        # 3. Strict mode verification evidence requirement
        if policy == "strict" and has_mutations and not state.verified_after_last_mutation:
            errors.append(
                "Strict completion policy: files were modified/created but no verification tool "
                "(run_tests, verify_output, or run_linter) was executed after the last edit."
            )

        # 4. Critical validation checks (in PAV VALIDATE phase)
        if validation_checks is not None:
            if has_mutations and state.partial_tests_only_after_last_mutation:
                errors.append(
                    "PAV VALIDATE requires running the complete test suite after code edits; "
                    "only impacted/targeted subset tests passed after the last edit. "
                    "Run run_tests without subset targets."
                )
            critical = [c for c in validation_checks if c.is_critical]
            failed_checks = [c for c in critical if not c.passed]
            if not critical or failed_checks:
                if failed_checks:
                    errors.extend(
                        f"Validation check failed [{c.name}]: {c.output[:200]}"
                        for c in failed_checks
                    )
                else:
                    errors.append("No critical validation checks succeeded.")

        if errors:
            return False, errors, TerminationReason.VERIFICATION_FAILED
        return True, [], TerminationReason.SUCCESS


class ExecutionStateManager:
    """Authoritative FSM orchestrator and persistence coordinator for a coding run."""

    def __init__(
        self,
        state: ExecutionState,
        config: Config,
        storage: SessionStore | None = None,
        control: ExecutionControl | None = None,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.state = state
        self.config = config
        self.storage = storage
        self.control = control or ExecutionControl()
        self.budget = BudgetMonitor(state, config, clock_fn=clock_fn)
        self.loop_detector = LoopDetector(state, config)

    @classmethod
    def create(
        cls,
        session_id: str,
        requirement: str,
        mode: str,
        config: Config,
        storage: SessionStore | None = None,
        control: ExecutionControl | None = None,
        parent_run_id: str = "",
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> ExecutionStateManager:
        """Create a fresh ExecutionStateManager in CREATED state."""
        run_id = f"run_{int(time.time())}_{uuid.uuid4().hex[:8]}"
        state = ExecutionState(
            run_id=run_id,
            session_id=session_id,
            requirement=requirement,
            mode=mode,
            parent_run_id=parent_run_id,
            status=ExecutionStatus.CREATED,
            current_phase="PLAN" if mode == "pav" else "DIRECT",
        )
        return cls(
            state=state,
            config=config,
            storage=storage,
            control=control,
            clock_fn=clock_fn,
        )

    @classmethod
    def load_for_recovery(
        cls,
        storage: SessionStore,
        run_id: str,
        config: Config,
        control: ExecutionControl | None = None,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> ExecutionStateManager | None:
        """Load a PAUSED or stale interrupted run from SQLite and prepare recovery."""
        rec = storage.get_execution_run(run_id)
        if not rec:
            return None
        state = ExecutionState.from_json(rec.state_json)
        mgr = cls(
            state=state,
            config=config,
            storage=storage,
            control=control,
            clock_fn=clock_fn,
        )
        if state.status in _STALE_IN_FLIGHT_STATUSES:
            mgr.transition(
                ExecutionStatus.RECOVERING,
                trigger="detect_stale_on_load",
                detail="Recovered interrupted run from prior process",
            )
        elif state.status == ExecutionStatus.PAUSED:
            mgr.transition(
                ExecutionStatus.RECOVERING,
                trigger="resume_run",
                detail="Resuming paused run",
            )
        elif state.status == ExecutionStatus.RECOVERING:
            pass
        else:
            raise InvalidStateTransitionError(
                f"Run '{run_id}' is in terminal state '{state.status.value}' and cannot be resumed."
            )
        return mgr

    def transition(
        self,
        to_status: ExecutionStatus,
        trigger: str,
        to_phase: str | None = None,
        cycle: int | None = None,
        reason: TerminationReason | None = None,
        detail: str = "",
        persist: bool = True,
    ) -> None:
        """Validate and execute an FSM state transition with audit persistence."""
        from_status = self.state.status
        allowed = ALLOWED_TRANSITIONS.get(from_status, set())
        if to_status not in allowed:
            raise InvalidStateTransitionError(
                f"Illegal state transition: {from_status.value} -> {to_status.value} (trigger={trigger})"
            )

        from_phase = self.state.current_phase
        next_phase = to_phase if to_phase is not None else from_phase

        # Manage active wall-clock timer segments across lifecycle changes
        if to_status == ExecutionStatus.RUNNING:
            self.budget.start_segment()
        elif to_status in {
            ExecutionStatus.PAUSED,
            ExecutionStatus.CANCELLING,
            ExecutionStatus.COMPLETED,
            ExecutionStatus.FAILED,
            ExecutionStatus.CANCELLED,
            ExecutionStatus.TIMED_OUT,
            ExecutionStatus.BUDGET_EXCEEDED,
            ExecutionStatus.LOOP_DETECTED,
        }:
            self.budget.pause_segment()

        now = time.time()
        self.state.status = to_status
        self.state.current_phase = next_phase
        if cycle is not None:
            self.state.cycle = cycle
        if to_phase is not None and to_phase != from_phase:
            self.state.phase_iterations = 0
        if reason is not None:
            self.state.termination_reason = reason.value
        self.state.updated_at = now
        if to_status.is_terminal:
            self.state.completed_at = now
        self.state.transition_seq += 1

        trans_rec = ExecutionTransitionRecord(
            run_id=self.state.run_id,
            seq=self.state.transition_seq,
            from_status=from_status.value,
            to_status=to_status.value,
            from_phase=from_phase,
            to_phase=next_phase,
            trigger=trigger,
            detail=detail[:500],
            created_at=now,
        )
        if persist:
            self.persist_snapshot(transition=trans_rec)

    def persist_snapshot(self, transition: ExecutionTransitionRecord | None = None) -> None:
        """Write current ExecutionState snapshot (and optional transition) to SQLite."""
        self.budget.flush_segment()
        self.state.updated_at = time.time()
        if not self.storage:
            return
        run_rec = ExecutionRunRecord(
            run_id=self.state.run_id,
            session_id=self.state.session_id,
            parent_run_id=self.state.parent_run_id,
            requirement=self.state.requirement,
            mode=self.state.mode,
            status=self.state.status.value,
            termination_reason=self.state.termination_reason,
            current_phase=self.state.current_phase,
            cycle=self.state.cycle,
            total_iterations=self.state.total_iterations,
            active_elapsed_seconds=self.state.active_elapsed_seconds,
            input_tokens=self.state.input_tokens,
            output_tokens=self.state.output_tokens,
            total_cost_usd=self.state.total_cost_usd,
            checkpoint_id=self.state.checkpoint_id,
            message_watermark_id=self.state.message_watermark_id,
            state_json=self.state.to_json(),
            error_summary=self.state.errors[-1] if self.state.errors else "",
            created_at=self.state.created_at,
            updated_at=self.state.updated_at,
            completed_at=self.state.completed_at,
        )
        self.storage.upsert_execution_run(run_rec, transition=transition)

    def mark_phase(self, phase: str, cycle: int = 0) -> None:
        """Advance execution sub-phase while in RUNNING state and record history."""
        if phase == "DIRECT":
            label = "DIRECT"
        else:
            label = phase if phase == AgentPhase.PLAN.value else f"{phase}-{cycle}"
            if not self.state.phase_history or self.state.phase_history[-1] != label:
                self.state.phase_history.append(label)
        self.transition(
            ExecutionStatus.RUNNING,
            trigger="phase_advance",
            to_phase=phase,
            cycle=cycle,
            detail=label,
        )

    def check_interrupts(self) -> StopDirective:
        """Inspect cooperative ExecutionControl for cancellation or pause requests."""
        if self.control.is_cancelled():
            return StopDirective(
                should_stop=True,
                target_status=ExecutionStatus.CANCELLED,
                reason=TerminationReason.USER_CANCELLED,
                message=self.control.cancel_reason or "Execution cancelled by user.",
            )
        if self.control.is_paused():
            return StopDirective(
                should_stop=True,
                target_status=ExecutionStatus.PAUSED,
                reason=TerminationReason.USER_PAUSED,
                message=self.control.pause_reason or "Execution paused by user.",
            )
        return StopDirective(should_stop=False)

    def before_turn(self) -> tuple[StopDirective, list[str]]:
        """Run pre-turn interrupt and budget checks."""
        intr = self.check_interrupts()
        if intr.should_stop:
            return intr, []
        return self.budget.check_before_turn()

    def increment_iteration(self) -> None:
        """Advance iteration counters right before dispatching an LLM call."""
        self.state.total_iterations += 1
        self.state.phase_iterations += 1

    def record_llm_turn(self, usage: TokenUsage) -> tuple[StopDirective, list[str]]:
        """Record LLM response tokens/cost and verify cumulative budgets."""
        return self.budget.record_usage_and_check(usage)

    def allowed_tool_definitions(self, definitions: list[ToolDefinition]) -> list[ToolDefinition]:
        """Return tool definitions allowed in the active phase."""
        enforce = getattr(self.config, "enforce_phase_tool_policy", True)
        return ToolPhasePolicy.filter_definitions(
            definitions, self.state.current_phase, enforce=enforce
        )

    def is_tool_allowed(self, tool_name: str) -> bool:
        """Verify whether ``tool_name`` is permitted in the active phase."""
        enforce = getattr(self.config, "enforce_phase_tool_policy", True)
        allowed = ToolPhasePolicy.allowed_tools_for_phase(self.state.current_phase, enforce=enforce)
        return allowed is None or tool_name in allowed

    def handle_exception(self, exc: Exception, summary: str = "") -> None:
        """Transition cleanly to FAILED upon an unexpected runtime exception and persist state."""
        tb_str = traceback.format_exc()
        self.state.last_error_traceback = tb_str[-2000:]
        err_msg = f"Unexpected execution error: {exc}"
        if err_msg not in self.state.errors:
            self.state.errors.append(err_msg)
        if summary:
            self.state.last_summary = summary

        if self.state.status == ExecutionStatus.CREATED:
            self.transition(
                ExecutionStatus.INITIALIZING,
                trigger="exception_during_create",
                persist=False,
            )
        if not self.state.status.is_terminal:
            if self.state.status == ExecutionStatus.PAUSED:
                self.transition(ExecutionStatus.RECOVERING, trigger="exception_on_paused", persist=False)
            self.transition(
                ExecutionStatus.FAILED,
                trigger="unexpected_exception",
                reason=TerminationReason.UNEXPECTED_EXCEPTION,
                detail=str(exc),
            )

    def finalize(
        self,
        status: ExecutionStatus,
        reason: TerminationReason,
        summary: str = "",
        detail: str = "",
    ) -> None:
        """Finalize run into PAUSED or a terminal status cleanly."""
        if summary:
            self.state.last_summary = summary

        if status == ExecutionStatus.CANCELLED and self.state.status != ExecutionStatus.CANCELLING:
            if self.state.status in {ExecutionStatus.INITIALIZING, ExecutionStatus.RUNNING}:
                self.transition(
                    ExecutionStatus.CANCELLING,
                    trigger="cancel_signal",
                    reason=reason,
                    detail=detail,
                    persist=False,
                )

        if self.state.status == status:
            if status.is_terminal:
                self.state.completed_at = time.time()
            self.persist_snapshot()
            return

        if not self.state.status.is_terminal:
            self.transition(
                status,
                trigger=reason.value,
                reason=reason,
                detail=detail,
            )

    def repair_dangling_tool_calls(self, messages: list[dict[str, Any]]) -> bool:
        """Ensure every assistant tool_calls turn has matching tool_results entries.

        Returns True if any synthetic repair entries were added.
        """
        repaired_any = False
        rebuilt: list[dict[str, Any]] = []
        idx = 0
        while idx < len(messages):
            msg = messages[idx]
            rebuilt.append(msg)
            tool_calls = msg.get("tool_calls") or []
            if msg.get("role") == "assistant" and tool_calls:
                next_msg = messages[idx + 1] if (idx + 1) < len(messages) else None
                if next_msg is not None and next_msg.get("role") == "tool_results":
                    existing_res = list(next_msg.get("results") or [])
                    done_ids = {
                        r.tool_use_id if isinstance(r, ToolResult) else r.get("tool_use_id")
                        for r in existing_res
                    }
                    missing = [
                        ToolResult(
                            tool_use_id=tc.id,
                            content="Recovered from unexpected termination before tool result was recorded.",
                            is_error=True,
                        )
                        for tc in tool_calls
                        if tc.id not in done_ids
                    ]
                    if missing:
                        repaired_any = True
                        rebuilt.append({"role": "tool_results", "results": existing_res + missing})
                        idx += 2
                        continue
                else:
                    repaired_any = True
                    synthetic = [
                        ToolResult(
                            tool_use_id=tc.id,
                            content="Recovered from unexpected termination before tool result was recorded.",
                            is_error=True,
                        )
                        for tc in tool_calls
                    ]
                    rebuilt.append({"role": "tool_results", "results": synthetic})
                    if next_msg is None and self.storage:
                        row_id = self.storage.save_message(
                            self.state.session_id,
                            role="tool_results",
                            results=synthetic,
                        )
                        if row_id > 0:
                            self.state.message_watermark_id = row_id
            idx += 1

        if repaired_any:
            messages[:] = rebuilt
            note = "Recovered dangling tool call state from interrupted execution."
            if note not in self.state.errors:
                self.state.errors.append(note)
            self.persist_snapshot()
        return repaired_any

    def to_agent_result(self) -> AgentResult:
        """Build an AgentResult projecting current ExecutionState safely."""
        elapsed = self.budget.current_active_elapsed()
        succeeded = self.state.status == ExecutionStatus.COMPLETED
        return AgentResult(
            success=succeeded,
            summary=self.state.last_summary,
            files_modified=list(self.state.files_modified),
            files_created=list(self.state.files_created),
            files_deleted=list(self.state.files_deleted),
            commands_run=list(self.state.commands_run),
            errors=list(self.state.errors),
            total_tokens=TokenUsage(
                input_tokens=self.state.input_tokens,
                output_tokens=self.state.output_tokens,
            ),
            checkpoint_id=self.state.checkpoint_id,
            total_cost=self.state.total_cost_usd,
            plan_text=self.state.plan_text,
            validation_checks=list(self.state.validation_checks),
            replan_count=self.state.cycle if self.state.mode == "pav" else 0,
            phase_history=list(self.state.phase_history),
            complexity=self.state.complexity,
            run_id=self.state.run_id,
            termination_status=self.state.status.value,
            termination_reason=self.state.termination_reason,
            elapsed_seconds=elapsed,
            total_iterations=self.state.total_iterations,
            resumed_from_run_id=self.state.parent_run_id,
        )
