"""Core Agent Loop orchestration for Coder Agent."""

from __future__ import annotations

import ast
import concurrent.futures
import logging
import re
import signal
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Generator

from coder_agent.compactor import compact_history
from coder_agent.execution_state import (
    CompletionEvaluator,
    ExecutionControl,
    ExecutionStateManager,
    StopDirective,
)
from coder_agent.git import GitManager
from coder_agent.providers.resilience import RetryConfig, RetryInterruptedError
from coder_agent.storage.db import SessionStore
from coder_agent.types import (
    AgentPhase,
    AgentResult,
    ExecutionStatus,
    Message,
    TerminationReason,
    ToolCall,
    ToolResult,
    ValidationCheck,
)

if TYPE_CHECKING:
    from coder_agent.config import Config
    from coder_agent.context import ContextBuilder
    from coder_agent.logger import setup_logger
    from coder_agent.providers.base import LLMProvider
    from coder_agent.safety import SafetyGuard
    from coder_agent.tools import ToolRegistry
    from coder_agent.ui import UI


_PLAN_INJECTION = """\
╔══════════════════════════════════════════════════════╗
║  PHASE: PLAN                                         ║
╚══════════════════════════════════════════════════════╝

- This phase is strictly read-only.
- Identify all affected modules and trace their dependencies.
- Inspect existing implementations and related tests.
- Identify potential regressions and backward compatibility concerns.
- Break complex requirements into independently verifiable steps.
- Explicitly list assumptions and unresolved questions.
- Do not implement anything.

Before making any changes, analyze the task and produce a structured plan.
Use read_file, list_directory, search_code freely to explore the codebase.
Output your plan in this format:

<plan>
UNDERSTANDING: [what exactly is being asked]
ROOT_CAUSE: [what is broken or missing and why]
APPROACH: [high-level strategy]
STEPS:
  1. [specific action]
  2. [specific action]
VALIDATION_STRATEGY: [how you will verify BEHAVIORAL correctness, beyond just tests]
RISK_AREAS: [what could go wrong]
</plan>

State your plan clearly before proceeding.
"""

_ACT_INJECTION = """\
╔══════════════════════════════════════════════════════╗
║  PHASE: ACT                                          ║
╚══════════════════════════════════════════════════════╝

- Follow the approved implementation plan.
- Track completed and pending implementation steps.
- Implement the complete requested functionality.
- Reassess dependencies when new information is discovered.
- Do not silently skip requirements.
- Update the implementation plan when a significant change becomes necessary.
- Run targeted sanity checks during development.

Execute your plan. Make all necessary code changes using edit_file / write_file.
You may run quick sanity checks (run_command, run_tests) during implementation
if it helps you, but comprehensive validation will occur in the next phase.
When done with all changes, summarize what was modified.
"""

_VALIDATE_INJECTION = """\
╔══════════════════════════════════════════════════════╗
║  PHASE: VALIDATE                                     ║
╚══════════════════════════════════════════════════════╝

- This phase is strictly read-only.
- Execute verification commands; do not assume results.
- Report actual tool execution results and exit codes.
- Distinguish PASS, FAIL, and NOT RUN.
- Verify all explicitly requested requirements.
- Never claim success without supporting execution evidence.
- Do not modify code to resolve failures.

Thoroughly validate your changes. Do NOT modify any files in this phase.
Run these checks in order and report each as PASS or FAIL:

1. TESTS: run_tests or run_command -> all pass?
2. STATIC ANALYSIS: run_linter (if applicable) -> any errors?
3. BEHAVIORAL: use verify_output or run_command to run the program with real inputs.
   Confirm the ACTUAL OUTPUT matches expected behavior.
   Do NOT just rely on unit tests passing — verify behavioral correctness!
4. REGRESSION: Ensure unrelated functionality is not broken.

Format your validation report clearly:
  [PASS] Tests: all passed
  [FAIL] Behavioral: expected '42' but got 'None'
  ...

If all critical checks pass, conclude with "VALIDATION COMPLETE — ALL CHECKS PASSED".
If any fail, conclude with "VALIDATION FAILED" and specify the exact failure details.
"""

_DIAGNOSE_INJECTION = """\
╔══════════════════════════════════════════════════════╗
║  PHASE: DIAGNOSE -> REPLAN                           ║
╚══════════════════════════════════════════════════════╝

- This phase is strictly read-only.
- Analyze actual validation failures.
- Distinguish implementation defects from pre-existing issues.
- Identify root causes instead of treating symptoms.
- Revise only the affected implementation steps.
- Do not modify files; leave implementation to ACT.

One or more validation checks FAILED. Do not give up — analyze and replan.

1. DIAGNOSIS: What specifically went wrong? Why did the previous approach fail?
2. ROOT CAUSE UPDATE: Was the original root cause analysis accurate?
3. REVISED PLAN: Produce an updated <plan>...</plan> with the corrected approach.
4. Then proceed directly to making the fixes.
"""


class Agent:
    """Autonomous coding agent loop handling planning, tool execution, test verification, and recovery."""

    def __init__(
        self,
        provider: LLMProvider,
        tools: ToolRegistry,
        context: ContextBuilder,
        safety: SafetyGuard,
        config: Config,
        ui: UI,
        logger: logging.Logger | None = None,
        session_id: str | None = None,
        storage: SessionStore | None = None,
        control: ExecutionControl | None = None,
    ):
        self.provider = provider
        self.tools = tools
        self.context = context
        self.safety = safety
        self.config = config
        self.ui = ui
        self.logger = logger or logging.getLogger("coder_agent")
        self.git = GitManager(config.project_dir)
        self.storage = storage or SessionStore(config.project_dir)
        provider_name = str(getattr(provider, "name", "unknown")) if provider else ""
        model_name = str(config.model) if config and config.model else ""
        self.session_id = self.storage.create_session(
            session_id=session_id,
            provider=provider_name,
            model=model_name,
        )
        self.messages: list[dict[str, Any]] = []
        self._last_phase_history: list[str] = []
        self._last_plan_text: str = ""
        self._last_run_id: str = ""
        self.control: ExecutionControl = control or ExecutionControl()
        self._active_state_manager: ExecutionStateManager | None = None

    def _build_system_prompt(self, project_context: str) -> str:
        return f"""You are a senior AI software engineer and autonomous coding agent CLI.
Your goal is to inspect codebases, implement precise modifications, run builds and tests, diagnose any failures, fix them, and report results cleanly.

# Core Operating Principles
1. **Understand First**: Explore the existing codebase structure with `list_directory`, `search_code`, and `read_file` before making any assumptions or modifications.
2. **Precision & Preservation**: Preserve existing style, naming conventions, and unrelated functionality. Avoid unintended edits.
3. **Verification**: Always run existing unit tests or test commands using `run_command` to verify your changes. If tests fail, analyze the error output and iteratively fix your code until tests pass.
4. **Actionable Communication**: State your concise plan, execute tools, and upon finishing provide a clear summary of all modified files and verified test results.

# Available Tools
- `read_file`: Read specific files or line slices (with line numbers).
- `edit_file`: Make precise, targeted changes to existing files by replacing unique snippets. ALWAYS prefer this over write_file for existing code!
- `write_file`: Create brand new files or completely rewrite files.
- `delete_file`: Delete unnecessary files (subject to confirmation).
- `list_directory`: Recursively inspect directory tree.
- `search_code`: Regex search across all code files.
- `run_command`: Run tests, linters, package builds, or scripts.
- `run_tests`: Run targeted tests with framework auto-detection and concise failure diagnostics.
- `git_diff`: View git diff of modified files to verify your changes or inspect repository state.
- `run_linter`: Auto-detect and run mypy/ruff/flake8/eslint/cargo clippy for static analysis.
- `verify_output`: Run a command and assert it produces expected output. Use to verify BEHAVIORAL correctness.

{project_context}
"""

    @staticmethod
    def _record_side_effects_into(
        tool_call: ToolCall,
        tool_result: ToolResult,
        files_created: list[str],
        files_modified: list[str],
        files_deleted: list[str],
        commands_run: list[dict[str, Any]],
        errors: list[str],
    ) -> None:
        """Shared side-effect recorder writing into either AgentResult or ExecutionState lists."""
        name = tool_call.name
        inputs = tool_call.input or {}

        if name in ("run_command", "run_tests", "verify_output", "run_linter"):
            if name == "run_command":
                cmd_str = inputs.get("command", "")
            elif name == "verify_output":
                cmd_str = f"verify_output: {inputs.get('command', '')}"
            elif name == "run_linter":
                cmd_str = f"run_linter: {inputs.get('path', '.')}"
            else:
                cmd_str = f"run_tests {inputs.get('targets', '')}"
            exit_code = 0
            if "exit code " in tool_result.content:
                try:
                    part = tool_result.content.split("exit code ")[1].split("]")[0]
                    exit_code = int(part)
                except Exception:
                    exit_code = 1 if tool_result.is_error else 0
            elif tool_result.is_error:
                exit_code = 1
            commands_run.append({"command": cmd_str, "exit_code": exit_code})

        if tool_result.is_error:
            errors.append(f"Tool {name} failed: {tool_result.content[:150]}")
            return

        if name in ("write_file", "edit_file"):
            filepath = inputs.get("path", "")
            if name == "write_file" and "Created new file" in tool_result.content:
                if filepath not in files_created:
                    files_created.append(filepath)
            else:
                if filepath not in files_modified and filepath not in files_created:
                    files_modified.append(filepath)

        elif name == "delete_file":
            filepath = inputs.get("path", "")
            if filepath not in files_deleted:
                files_deleted.append(filepath)

    def _track_tool_side_effects(
        self, tool_call: ToolCall, tool_result: ToolResult, result: AgentResult
    ) -> None:
        """Record created, modified, deleted files and commands into the AgentResult."""
        self._record_side_effects_into(
            tool_call=tool_call,
            tool_result=tool_result,
            files_created=result.files_created,
            files_modified=result.files_modified,
            files_deleted=result.files_deleted,
            commands_run=result.commands_run,
            errors=result.errors,
        )

    def _run_self_review(self, result: AgentResult) -> list[str]:
        """Perform autonomous self-review of modified files (AST syntax & sanity check)."""
        review_errors: list[str] = []
        project_path = Path(self.config.project_dir)

        for rel_file in result.files_modified + result.files_created:
            fpath = project_path / rel_file
            if not fpath.is_file():
                continue

            # Python AST syntax check
            if fpath.suffix.lower() == ".py":
                try:
                    content = fpath.read_text(encoding="utf-8", errors="replace")
                    ast.parse(content, filename=str(fpath))
                except SyntaxError as syn_err:
                    msg = (
                        f"Self-Review Error: SyntaxError in '{rel_file}' at line {syn_err.lineno}: "
                        f"{syn_err.msg}. Please fix this syntax error before concluding."
                    )
                    review_errors.append(msg)
                    self.logger.warning(msg)

        return review_errors

    def _truncate_tool_output(self, content: str) -> str:
        """Truncate overly large tool outputs to prevent context explosion."""
        limit = getattr(self.config, "max_tool_output_chars", 6000)
        if len(content) <= limit:
            return content
        head = content[: limit // 2]
        tail = content[-(limit // 4) :]
        trimmed = len(content) - (limit // 2) - (limit // 4)
        return f"{head}\n... [{trimmed:,} chars trimmed — output too large] ...\n{tail}"

    def _estimate_complexity(self, requirement: str) -> str:
        """Estimate task complexity based on word count and domain keywords."""
        words = len(requirement.split())
        req_lower = requirement.lower()
        architectural_keywords = {
            "refactor",
            "migrate",
            "redesign",
            "entire",
            "all files",
            "overhaul",
            "restructure",
            "architecture",
            "rewrite",
        }
        general_keywords = {
            "implement",
            "integrate",
            "debug",
            "fix bug",
            "feature",
            "add",
            "replace",
        }
        threshold = getattr(self.config, "complexity_threshold_words", 25)
        if words >= threshold or any(kw in req_lower for kw in architectural_keywords):
            return "complex"
        if words >= 12 or any(kw in req_lower for kw in general_keywords):
            return "medium"
        return "simple"

    def _should_use_pav(self, requirement: str) -> bool:
        """Decide whether to engage the Plan->Act->Validate loop."""
        mode = getattr(self.config, "reasoning_mode", "auto").lower()
        if mode == "always":
            return True
        if mode == "never":
            return False
        # auto mode:
        words = len(requirement.split())
        threshold = getattr(self.config, "complexity_threshold_words", 25)
        architectural_keywords = {
            "refactor", "migrate", "redesign", "entire", "all files",
            "overhaul", "restructure", "architecture", "rewrite",
        }
        has_arch_kw = any(kw in requirement.lower() for kw in architectural_keywords)
        return words >= threshold or has_arch_kw

    def _show_phase(self, phase: str | AgentPhase, cycle: int) -> None:
        """Display a phase banner in the terminal."""
        phase_str = str(phase.value if isinstance(phase, AgentPhase) else phase)
        cycle_label = f" (retry {cycle})" if cycle > 0 else ""
        icons = {
            AgentPhase.PLAN.value: "🗺",
            AgentPhase.ACT.value: "⚡",
            AgentPhase.VALIDATE.value: "🔍",
            AgentPhase.DIAGNOSE.value: "🩺",
        }
        icon = icons.get(phase_str, "⟳")
        self.ui.phase_banner(icon, phase_str, cycle_label)

    def _extract_plan_block(self, text: str) -> str:
        """Extract content between <plan>...</plan> tags, or return summary."""
        m = re.search(r"<plan>(.*?)</plan>", text, re.DOTALL | re.IGNORECASE)
        return m.group(1).strip() if m else text.strip()

    def _parse_validation_checks(self, text: str) -> list[ValidationCheck]:
        """Parse [PASS]/[FAIL] markers from LLM validation output."""
        checks: list[ValidationCheck] = []
        for line in text.splitlines():
            m_pass = re.match(r"^.*\[PASS\]\s*(.+?)(?::\s*(.*))?$", line, re.IGNORECASE)
            m_fail = re.match(r"^.*\[FAIL\]\s*(.+?)(?::\s*(.*))?$", line, re.IGNORECASE)
            if m_pass:
                name = m_pass.group(1).strip()
                out = (m_pass.group(2) or "").strip()
                checks.append(ValidationCheck(name=name, passed=True, output=out))
            elif m_fail:
                name = m_fail.group(1).strip()
                out = (m_fail.group(2) or "").strip()
                checks.append(ValidationCheck(name=name, passed=False, output=out))

        if not checks:
            upper = text.upper()
            all_passed = ("ALL CHECKS PASSED" in upper or "VALIDATION COMPLETE" in upper) and ("FAIL" not in upper)
            checks.append(ValidationCheck(name="validation_overall", passed=all_passed, output=text[:200]))

        return checks

    def _persist_message(self, **kwargs) -> int:
        try:
            row_id = self.storage.save_message(self.session_id, **kwargs)
            return int(row_id or 0)
        except Exception as e:
            self.logger.debug("Failed to persist message: %s", e)
            return 0

    def _append_and_persist(self, esm: ExecutionStateManager, **msg_kwargs: Any) -> None:
        """Append message to in-memory history, persist to SQLite, and advance watermark."""
        msg: dict[str, Any] = {"role": msg_kwargs["role"]}
        if "content" in msg_kwargs:
            msg["content"] = msg_kwargs["content"]
        if "tool_calls" in msg_kwargs:
            msg["tool_calls"] = msg_kwargs["tool_calls"]
        if "results" in msg_kwargs:
            msg["results"] = msg_kwargs["results"]
        self.messages.append(msg)

        row_id = self._persist_message(**msg_kwargs)
        if row_id > 0:
            esm.state.message_watermark_id = row_id

    def _sync_agent_caches(self, esm: ExecutionStateManager) -> None:
        """Keep legacy Agent inspection attributes synchronized with ExecutionState."""
        self._last_phase_history = list(esm.state.phase_history)
        self._last_plan_text = esm.state.plan_text
        self._last_run_id = esm.state.run_id

    def _apply_stop_directive(
        self, esm: ExecutionStateManager, directive: StopDirective
    ) -> None:
        """Apply a guardrail, pause, or cancellation StopDirective to ExecutionStateManager."""
        if not directive.target_status or not directive.reason:
            return
        if directive.target_status in {
            ExecutionStatus.FAILED,
            ExecutionStatus.TIMED_OUT,
            ExecutionStatus.BUDGET_EXCEEDED,
            ExecutionStatus.LOOP_DETECTED,
        }:
            if directive.message and directive.message not in esm.state.errors:
                esm.state.errors.append(directive.message)
            self.ui.warning(directive.message or f"Stopped: {directive.target_status.value}")
        elif directive.target_status == ExecutionStatus.PAUSED:
            self.ui.warning(directive.message or "Execution paused at safe checkpoint.")
            if not esm.state.last_summary:
                esm.state.last_summary = (
                    f"Execution paused (run_id={esm.state.run_id}, phase={esm.state.current_phase}). "
                    "Use /resume or --resume to continue."
                )
        elif directive.target_status == ExecutionStatus.CANCELLED:
            self.ui.warning(directive.message or "Execution cancelled by user.")
            if "Execution cancelled by user" not in esm.state.errors:
                esm.state.errors.append(directive.message or "Execution cancelled by user")

        esm.finalize(
            directive.target_status,
            directive.reason,
            detail=directive.message,
        )

    @contextmanager
    def _provider_retry_context(
        self, esm: ExecutionStateManager
    ) -> Generator[None, None, None]:
        """Bind cooperative cancel/time hooks onto provider RetryConfig if supported."""
        retry_cfg = getattr(self.provider, "retry_config", None)
        if not isinstance(retry_cfg, RetryConfig):
            yield
            return

        orig_cancel = retry_cfg.cancel_check
        orig_sleep = retry_cfg.sleep_fn
        orig_rem = retry_cfg.remaining_time_fn
        retry_cfg.cancel_check = esm.control.should_interrupt
        retry_cfg.remaining_time_fn = esm.budget.remaining_seconds
        retry_cfg.sleep_fn = lambda s: esm.control.wait_interruptible(
            s, remaining_budget_fn=esm.budget.remaining_seconds
        )
        try:
            yield
        finally:
            retry_cfg.cancel_check = orig_cancel
            retry_cfg.sleep_fn = orig_sleep
            retry_cfg.remaining_time_fn = orig_rem

    @contextmanager
    def _signal_guard(self, esm: ExecutionStateManager) -> Generator[None, None, None]:
        """Install cooperative SIGINT handler during active execution on the main thread."""
        if threading.current_thread() is not threading.main_thread():
            yield
            return

        prev_handler = signal.getsignal(signal.SIGINT)
        interrupt_mode = getattr(self.config, "interrupt_behavior", "pause").lower()
        sigint_count = 0

        def _on_sigint(signum: int, frame: Any) -> None:
            nonlocal sigint_count
            sigint_count += 1
            if interrupt_mode == "pause" and sigint_count == 1:
                esm.control.request_pause("Execution paused by user (Ctrl+C).")
                self.ui.warning(
                    "\n[Ctrl+C received: pausing cleanly at safe boundary... Press Ctrl+C again to cancel immediately.]"
                )
                return
            esm.control.request_cancel("User forced cancellation with Ctrl+C.")
            raise KeyboardInterrupt

        try:
            signal.signal(signal.SIGINT, _on_sigint)
            yield
        finally:
            try:
                signal.signal(signal.SIGINT, prev_handler)
            except Exception:
                pass

    def _invoke_tool_with_budget(self, tc: ToolCall, esm: ExecutionStateManager) -> ToolResult:
        """Execute a tool call while capping command timeout against remaining wall-clock budget."""
        rem = esm.budget.remaining_seconds()
        if rem is not None and tc.name in ("run_command", "run_tests", "verify_output"):
            capped_sec = max(1, int(rem))
            new_inputs = dict(tc.input or {})
            existing = new_inputs.get("timeout")
            if isinstance(existing, (int, float)) and existing > 0:
                new_inputs["timeout"] = min(existing, capped_sec)
            else:
                new_inputs["timeout"] = capped_sec
            return self.tools.execute(ToolCall(id=tc.id, name=tc.name, input=new_inputs))
        return self.tools.execute(tc)

    def _complete_unexecuted_tool_calls(
        self,
        esm: ExecutionStateManager,
        tool_calls: list[ToolCall],
        existing_results: list[ToolResult],
        reason_text: str,
    ) -> None:
        """Fill synthetic ToolResult entries for unfinished tool calls so messages remain API-valid."""
        done_ids = {r.tool_use_id for r in existing_results}
        results = list(existing_results)
        for tc in tool_calls:
            if tc.id not in done_ids:
                results.append(
                    ToolResult(
                        tool_use_id=tc.id,
                        content=reason_text,
                        is_error=True,
                    )
                )
        self._append_and_persist(esm, role="tool_results", results=results)

    def _run_tool_batch(
        self, esm: ExecutionStateManager, tool_calls: list[ToolCall]
    ) -> None:
        """Validate, execute, record, and persist a batch of LLM tool calls."""
        tool_results: list[ToolResult] = []
        loop_warnings: list[str] = []
        executable: list[ToolCall] = []

        for tc in tool_calls:
            if not esm.is_tool_allowed(tc.name):
                res = ToolResult(
                    tool_use_id=tc.id,
                    content=(
                        f"Policy violation: Tool '{tc.name}' is not permitted "
                        f"in phase '{esm.state.current_phase}'."
                    ),
                    is_error=True,
                )
                tool_results.append(res)
                self._record_side_effects_into(
                    tc,
                    res,
                    esm.state.files_created,
                    esm.state.files_modified,
                    esm.state.files_deleted,
                    esm.state.commands_run,
                    esm.state.errors,
                )
                continue

            action, detail = esm.loop_detector.evaluate_next_call(tc)
            if action == "abort":
                abort_msg = detail or f"Repeated tool-call loop detected on '{tc.name}'."
                self._complete_unexecuted_tool_calls(esm, tool_calls, tool_results, abort_msg)
                self._apply_stop_directive(
                    esm,
                    StopDirective(
                        should_stop=True,
                        target_status=ExecutionStatus.LOOP_DETECTED,
                        reason=TerminationReason.REPEATED_TOOL_LOOP,
                        message=abort_msg,
                    ),
                )
                return
            if action == "warn" and detail and detail not in loop_warnings:
                loop_warnings.append(detail)
                self.ui.warning(f"[Loop Guard]: {detail}")

            executable.append(tc)

        if executable:
            read_only_names = {"read_file", "search_code", "list_directory", "git_diff"}
            can_parallelize = len(executable) > 1 and all(
                tc.name in read_only_names for tc in executable
            )

            if can_parallelize:
                self.ui.info(f"Executing {len(executable)} read-only requests in parallel...")
                with concurrent.futures.ThreadPoolExecutor(
                    max_workers=min(4, len(executable))
                ) as executor:
                    future_to_tc = {
                        executor.submit(self._invoke_tool_with_budget, tc, esm): tc
                        for tc in executable
                    }
                    for future in concurrent.futures.as_completed(future_to_tc):
                        tc = future_to_tc[future]
                        try:
                            tool_res = future.result()
                        except Exception as e:
                            tool_res = ToolResult(
                                tool_use_id=tc.id,
                                content=f"Error executing {tc.name}: {e}",
                                is_error=True,
                            )
                        tool_res.content = self._truncate_tool_output(tool_res.content)
                        tool_results.append(tool_res)
                        esm.loop_detector.record_outcome(tc, tool_res.is_error)
                        self._record_side_effects_into(
                            tc,
                            tool_res,
                            esm.state.files_created,
                            esm.state.files_modified,
                            esm.state.files_deleted,
                            esm.state.commands_run,
                            esm.state.errors,
                        )
            else:
                for tc in executable:
                    pre_dir = esm.check_interrupts()
                    if not pre_dir.should_stop:
                        pre_dir = esm.budget.check_time_limit()
                    if pre_dir.should_stop:
                        self._complete_unexecuted_tool_calls(
                            esm,
                            tool_calls,
                            tool_results,
                            pre_dir.message or "Execution interrupted before tool execution.",
                        )
                        self._apply_stop_directive(esm, pre_dir)
                        return

                    args_summary = ", ".join(f"{k}={v!r}" for k, v in (tc.input or {}).items())
                    if len(args_summary) > 80:
                        args_summary = args_summary[:77] + "..."
                    self.ui.info(f"Tool Request: {self.ui.bold(tc.name)}({args_summary})")

                    try:
                        tool_res = self._invoke_tool_with_budget(tc, esm)
                    except KeyboardInterrupt:
                        self.ui.warning(f"\n[Tool {tc.name} interrupted by user with Ctrl+C]")
                        tool_res = ToolResult(
                            tool_use_id=tc.id,
                            content="Operation interrupted by user (Ctrl+C).",
                            is_error=True,
                        )
                        tool_res.content = self._truncate_tool_output(tool_res.content)
                        tool_results.append(tool_res)
                        esm.loop_detector.record_outcome(tc, True)
                        self._record_side_effects_into(
                            tc,
                            tool_res,
                            esm.state.files_created,
                            esm.state.files_modified,
                            esm.state.files_deleted,
                            esm.state.commands_run,
                            esm.state.errors,
                        )
                        self._complete_unexecuted_tool_calls(
                            esm,
                            tool_calls,
                            tool_results,
                            "Operation interrupted by user (Ctrl+C).",
                        )
                        target_status = (
                            ExecutionStatus.PAUSED
                            if getattr(self.config, "interrupt_behavior", "pause").lower() == "pause"
                            and not esm.control.is_cancelled()
                            else ExecutionStatus.CANCELLED
                        )
                        target_reason = (
                            TerminationReason.USER_PAUSED
                            if target_status == ExecutionStatus.PAUSED
                            else TerminationReason.USER_CANCELLED
                        )
                        self._apply_stop_directive(
                            esm,
                            StopDirective(
                                should_stop=True,
                                target_status=target_status,
                                reason=target_reason,
                                message="Interrupted during tool execution (Ctrl+C).",
                            ),
                        )
                        return

                    tool_res.content = self._truncate_tool_output(tool_res.content)
                    tool_results.append(tool_res)
                    esm.loop_detector.record_outcome(tc, tool_res.is_error)
                    self._record_side_effects_into(
                        tc,
                        tool_res,
                        esm.state.files_created,
                        esm.state.files_modified,
                        esm.state.files_deleted,
                        esm.state.commands_run,
                        esm.state.errors,
                    )

                    if tool_res.is_error:
                        self.ui.warning(f"Tool {tc.name} reported error: {tool_res.content[:120]}")
                    else:
                        preview = tool_res.content.splitlines()[0] if tool_res.content else ""
                        if len(preview) > 100:
                            preview = preview[:97] + "..."
                        self.logger.debug("Tool %s executed: %s", tc.name, preview)

        self._append_and_persist(esm, role="tool_results", results=tool_results)

        if loop_warnings:
            nudge = (
                "[Loop Guard Warning]\n"
                + "\n".join(f"- {w}" for w in loop_warnings)
            )
            self._append_and_persist(esm, role="user", content=nudge)

        esm.persist_snapshot()

        post_dir = esm.check_interrupts()
        if not post_dir.should_stop:
            post_dir = esm.budget.check_time_limit()
        if post_dir.should_stop:
            self._apply_stop_directive(esm, post_dir)

    def _run_managed_phase(
        self,
        esm: ExecutionStateManager,
        system_prompt: str,
        run_self_review_on_end: bool = False,
        validate_completion: bool = False,
    ) -> str:
        """Execute a single phase or direct loop governed by ExecutionStateManager."""
        while esm.state.status == ExecutionStatus.RUNNING:
            pre_dir, pre_warnings = esm.before_turn()
            for w in pre_warnings:
                self.ui.warning(f"[Budget Warning]: {w}")
            if pre_dir.should_stop:
                self._apply_stop_directive(esm, pre_dir)
                return esm.state.last_summary

            esm.increment_iteration()
            step_header = f"Step {esm.state.total_iterations}/{self.config.max_iterations}"
            self.logger.debug("--- %s (%s) ---", step_header, esm.state.current_phase)

            token_budget = max(20000, self.config.max_tokens * 3)
            self.messages = compact_history(self.messages, token_budget=token_budget)

            raw_defs = self.tools.get_definitions()
            phase_defs = (
                esm.allowed_tool_definitions(raw_defs) if isinstance(raw_defs, list) else raw_defs
            )

            stream_gen = self.provider.stream_message(
                system=system_prompt,
                messages=self.messages,
                tools=phase_defs,
            )

            assistant_text_chunks: list[str] = []
            final_message: Message | None = None

            try:
                for chunk in stream_gen:
                    if isinstance(chunk, str):
                        assistant_text_chunks.append(chunk)
                        self.ui.stream_token(chunk)
                    elif isinstance(chunk, Message):
                        final_message = chunk
                    if esm.control.is_cancelled():
                        raise KeyboardInterrupt
            except (KeyboardInterrupt, RetryInterruptedError):
                if assistant_text_chunks:
                    print()
                intr_dir = esm.check_interrupts()
                if not intr_dir.should_stop:
                    intr_dir = esm.budget.check_time_limit()
                if not intr_dir.should_stop:
                    target_status = (
                        ExecutionStatus.PAUSED
                        if getattr(self.config, "interrupt_behavior", "pause").lower() == "pause"
                        and not esm.control.is_cancelled()
                        else ExecutionStatus.CANCELLED
                    )
                    target_reason = (
                        TerminationReason.USER_PAUSED
                        if target_status == ExecutionStatus.PAUSED
                        else TerminationReason.USER_CANCELLED
                    )
                    msg = (
                        "User paused LLM generation with Ctrl+C."
                        if target_status == ExecutionStatus.PAUSED
                        else "User interrupted LLM generation with Ctrl+C"
                    )
                    intr_dir = StopDirective(
                        should_stop=True,
                        target_status=target_status,
                        reason=target_reason,
                        message=msg,
                    )
                self._apply_stop_directive(esm, intr_dir)
                return ""
            except Exception as e:
                self.logger.error("LLM generation failed: %s", e)
                self.ui.error(f"LLM communication error: {e}")
                err_msg = f"LLM communication error: {e}"
                if err_msg not in esm.state.errors:
                    esm.state.errors.append(err_msg)
                esm.handle_exception(e)
                return ""

            if final_message is None:
                final_message = Message(
                    role="assistant",
                    content="".join(assistant_text_chunks),
                    stop_reason="end_turn",
                )

            if assistant_text_chunks:
                print()

            self._append_and_persist(
                esm,
                role="assistant",
                content=final_message.content,
                tool_calls=final_message.tool_calls,
            )

            usage_dir, usage_warnings = esm.record_llm_turn(final_message.usage)
            for w in usage_warnings:
                self.ui.warning(f"[Budget Warning]: {w}")

            if usage_dir.should_stop:
                if final_message.tool_calls:
                    self._complete_unexecuted_tool_calls(
                        esm,
                        final_message.tool_calls,
                        [],
                        usage_dir.message or "Budget exceeded before tool execution.",
                    )
                self._apply_stop_directive(esm, usage_dir)
                return final_message.content

            if final_message.stop_reason == "end_turn" and not final_message.tool_calls:
                feedback_errors: list[str] = []
                if validate_completion:
                    passed, feedback_errors, _ = CompletionEvaluator.evaluate(
                        esm.state, self.config, self._run_self_review, validation_checks=None
                    )
                elif run_self_review_on_end:
                    feedback_errors = self._run_self_review(esm.to_agent_result())

                if feedback_errors:
                    next_dir, _ = esm.before_turn()
                    if not next_dir.should_stop:
                        self.ui.warning(
                            f"[Self-Review / Completion Check]: Issues found ({len(feedback_errors)}). Triggering correction turn..."
                        )
                        self._append_and_persist(
                            esm, role="user", content="\n".join(feedback_errors)
                        )
                        esm.persist_snapshot()
                        continue

                    esm.state.errors.extend(feedback_errors)
                    self._apply_stop_directive(esm, next_dir)
                    return final_message.content

                self.logger.info("Agent concluded phase %s with end_turn.", esm.state.current_phase)
                summary = final_message.content
                if (run_self_review_on_end or validate_completion) and (
                    esm.state.files_modified or esm.state.files_created
                ):
                    count = len(esm.state.files_modified) + len(esm.state.files_created)
                    summary += f"\n[Self-Review: Verified {count} files, AST syntax valid]"
                esm.state.last_summary = summary
                esm.persist_snapshot()
                return summary

            if final_message.tool_calls:
                self._run_tool_batch(esm, final_message.tool_calls)
            else:
                esm.persist_snapshot()

        return esm.state.last_summary

    def pause(self, reason: str = "User requested pause") -> None:
        """Cooperatively request pause of any currently active run."""
        self.control.request_pause(reason)

    def cancel(self, reason: str = "User requested cancellation") -> None:
        """Cooperatively request cancellation of any currently active run."""
        self.control.request_cancel(reason)

    def _execute_managed_lifecycle(
        self,
        esm: ExecutionStateManager,
        system_prompt: str,
        resuming: bool = False,
    ) -> AgentResult:
        """Drive direct or PAV lifecycle using ExecutionStateManager until terminal or paused."""
        self._active_state_manager = esm
        try:
            with self._signal_guard(esm), self._provider_retry_context(esm):
                if esm.state.mode == "direct":
                    if not resuming:
                        self._append_and_persist(
                            esm, role="user", content=esm.state.requirement
                        )
                        self.logger.info(
                            "Starting agent loop for requirement: %s", esm.state.requirement
                        )
                        esm.mark_phase("DIRECT", 0)
                    else:
                        esm.transition(
                            ExecutionStatus.RUNNING,
                            trigger="resume_direct",
                            to_phase="DIRECT",
                            cycle=0,
                            detail="Resumed direct execution",
                        )

                    summary = self._run_managed_phase(
                        esm,
                        system_prompt,
                        run_self_review_on_end=True,
                        validate_completion=True,
                    )
                    if esm.state.status == ExecutionStatus.RUNNING:
                        esm.finalize(
                            ExecutionStatus.COMPLETED,
                            TerminationReason.SUCCESS,
                            summary=summary,
                        )
                else:
                    self.logger.info(
                        "Starting PAV agent loop for requirement: %s", esm.state.requirement
                    )
                    pending_resume_phase: str | None = (
                        esm.state.current_phase if resuming else None
                    )
                    start_cycle = esm.state.cycle if resuming else 0

                    # 1. PLAN Phase
                    if pending_resume_phase is None or pending_resume_phase == AgentPhase.PLAN.value:
                        self._show_phase(AgentPhase.PLAN, 0)
                        if pending_resume_phase == AgentPhase.PLAN.value:
                            esm.transition(
                                ExecutionStatus.RUNNING,
                                trigger="resume_plan",
                                to_phase=AgentPhase.PLAN.value,
                                cycle=0,
                            )
                            pending_resume_phase = None
                        else:
                            esm.mark_phase(AgentPhase.PLAN.value, 0)
                            plan_message = _PLAN_INJECTION + "\n\nTask:\n" + esm.state.requirement
                            self._append_and_persist(esm, role="user", content=plan_message)

                        plan_summary = self._run_managed_phase(esm, system_prompt)
                        if esm.state.status != ExecutionStatus.RUNNING:
                            self._sync_agent_caches(esm)
                            result = esm.to_agent_result()
                            self.ui.summary(result)
                            return result

                        esm.state.plan_text = self._extract_plan_block(plan_summary)
                        self._last_plan_text = esm.state.plan_text
                        esm.persist_snapshot()
                        start_cycle = 0

                    # 2. Cycles of [DIAGNOSE ->] ACT -> VALIDATE
                    for cycle in range(start_cycle, self.config.max_replan_cycles + 1):
                        # DIAGNOSE Phase (cycles > 0)
                        if cycle > 0 and (
                            pending_resume_phase is None
                            or pending_resume_phase == AgentPhase.DIAGNOSE.value
                        ):
                            self._show_phase(AgentPhase.DIAGNOSE, cycle)
                            if pending_resume_phase == AgentPhase.DIAGNOSE.value:
                                esm.transition(
                                    ExecutionStatus.RUNNING,
                                    trigger="resume_diagnose",
                                    to_phase=AgentPhase.DIAGNOSE.value,
                                    cycle=cycle,
                                )
                                pending_resume_phase = None
                            else:
                                esm.mark_phase(AgentPhase.DIAGNOSE.value, cycle)
                                failed = [
                                    c for c in esm.state.validation_checks if not c.passed
                                ]
                                failure_detail = (
                                    "\n".join(
                                        f"  - [{c.name}]: {c.output[:300]}" for c in failed
                                    )
                                    if failed
                                    else "Validation failed."
                                )
                                diag_msg = (
                                    _DIAGNOSE_INJECTION + f"\n\nFailed checks:\n{failure_detail}"
                                )
                                self._append_and_persist(esm, role="user", content=diag_msg)

                            diag_summary = self._run_managed_phase(esm, system_prompt)
                            if esm.state.status != ExecutionStatus.RUNNING:
                                break

                            revised = self._extract_plan_block(diag_summary)
                            if revised:
                                esm.state.plan_text = revised
                                self._last_plan_text = revised
                                esm.persist_snapshot()

                        # ACT Phase
                        act_summary = esm.state.last_summary
                        if (
                            pending_resume_phase is None
                            or pending_resume_phase == AgentPhase.ACT.value
                        ):
                            self._show_phase(AgentPhase.ACT, cycle)
                            if pending_resume_phase == AgentPhase.ACT.value:
                                esm.transition(
                                    ExecutionStatus.RUNNING,
                                    trigger="resume_act",
                                    to_phase=AgentPhase.ACT.value,
                                    cycle=cycle,
                                )
                                pending_resume_phase = None
                            else:
                                esm.mark_phase(AgentPhase.ACT.value, cycle)
                                act_msg = (
                                    _ACT_INJECTION
                                    if cycle == 0
                                    else _ACT_INJECTION
                                    + "\n\n(Proceeding with implementation according to revised plan)"
                                )
                                self._append_and_persist(esm, role="user", content=act_msg)

                            act_summary = self._run_managed_phase(
                                esm,
                                system_prompt,
                                run_self_review_on_end=True,
                                validate_completion=False,
                            )
                            if esm.state.status != ExecutionStatus.RUNNING:
                                break

                        # VALIDATE Phase
                        self._show_phase(AgentPhase.VALIDATE, cycle)
                        if pending_resume_phase == AgentPhase.VALIDATE.value:
                            esm.transition(
                                ExecutionStatus.RUNNING,
                                trigger="resume_validate",
                                to_phase=AgentPhase.VALIDATE.value,
                                cycle=cycle,
                            )
                            pending_resume_phase = None
                        else:
                            esm.mark_phase(AgentPhase.VALIDATE.value, cycle)
                            self._append_and_persist(esm, role="user", content=_VALIDATE_INJECTION)

                        val_summary = self._run_managed_phase(esm, system_prompt)
                        if esm.state.status != ExecutionStatus.RUNNING:
                            break

                        checks = self._parse_validation_checks(val_summary)
                        esm.state.validation_checks = checks

                        all_passed, eval_errors, _ = CompletionEvaluator.evaluate(
                            esm.state,
                            self.config,
                            self._run_self_review,
                            validation_checks=checks,
                        )

                        if all_passed:
                            esm.finalize(
                                ExecutionStatus.COMPLETED,
                                TerminationReason.SUCCESS,
                                summary=act_summary or val_summary,
                            )
                            break

                        for err in eval_errors:
                            if all(c.name not in err for c in checks):
                                checks.append(
                                    ValidationCheck(
                                        name="completion_criteria",
                                        passed=False,
                                        output=err,
                                    )
                                )
                        esm.state.validation_checks = checks

                        if cycle >= self.config.max_replan_cycles:
                            failed_names = [c.name for c in checks if not c.passed]
                            exhaust_msg = (
                                f"PAV loop exhausted after {cycle + 1} cycles. "
                                f"Failed checks: {failed_names}"
                            )
                            esm.state.errors.append(exhaust_msg)
                            esm.finalize(
                                ExecutionStatus.FAILED,
                                TerminationReason.MAX_REPLAN_CYCLES,
                                summary=act_summary or val_summary,
                                detail=exhaust_msg,
                            )
                            break
                        esm.persist_snapshot()

        except Exception as exc:
            self.logger.exception("Unhandled error during execution")
            esm.handle_exception(exc)
        finally:
            self._active_state_manager = None

        self._sync_agent_caches(esm)
        result = esm.to_agent_result()
        self.ui.summary(result)
        return result

    def _finalize_setup_abort(
        self,
        esm: ExecutionStateManager,
        exc: Exception | None = None,
        interrupted: bool = False,
    ) -> AgentResult:
        """Persist clean terminal failure/cancellation when run() or resume() setup fails."""
        if interrupted:
            self._apply_stop_directive(
                esm,
                StopDirective(
                    should_stop=True,
                    target_status=ExecutionStatus.CANCELLED,
                    reason=TerminationReason.USER_CANCELLED,
                    message="Execution cancelled during initialization/recovery (Ctrl+C).",
                ),
            )
        elif exc is not None:
            esm.handle_exception(exc)
        self._sync_agent_caches(esm)
        res = esm.to_agent_result()
        self.ui.summary(res)
        return res

    def resume(self, run_id: str | None = None) -> AgentResult:
        """Resume a PAUSED or interrupted execution run from SQLite."""
        self.control.reset()

        target_id = run_id
        if not target_id:
            rec = self.storage.get_latest_resumable_run(
                self.session_id
            ) or self.storage.get_latest_resumable_run()
            if not rec:
                msg = "No paused or recoverable execution run found."
                self.ui.warning(msg)
                return AgentResult(success=False, summary=msg, errors=[msg])
            target_id = rec.run_id

        try:
            esm = ExecutionStateManager.load_for_recovery(
                storage=self.storage,
                run_id=target_id,
                config=self.config,
                control=self.control,
            )
        except Exception as exc:
            msg = f"Cannot resume run '{target_id}': {exc}"
            self.ui.error(msg)
            return AgentResult(success=False, summary=msg, errors=[msg])

        if esm is None:
            msg = f"Execution run '{target_id}' was not found."
            self.ui.error(msg)
            return AgentResult(success=False, summary=msg, errors=[msg])

        self.session_id = esm.state.session_id
        loaded_msgs = self.storage.get_session_messages(
            self.session_id,
            max_message_id=esm.state.message_watermark_id,
        )
        if esm.state.message_watermark_id is not None or loaded_msgs:
            self.messages = loaded_msgs

        if esm.repair_dangling_tool_calls(self.messages):
            self.ui.warning(
                "Recovered dangling tool call(s) from interrupted execution before resuming."
            )

        already_prompted = bool(self.messages) and (
            esm.state.total_iterations > 0 or bool(esm.state.phase_history)
        )

        self.ui.info(
            f"Resuming run {self.ui.bold(esm.state.run_id)} at phase "
            f"{self.ui.cyan(esm.state.current_phase)} (cycle {esm.state.cycle}, "
            f"step {esm.state.total_iterations})..."
        )

        try:
            with self.ui.spinner("Rebuilding project context for recovery..."):
                project_context = self.context.build(self.config.project_dir)
            system_prompt = self._build_system_prompt(project_context)
        except KeyboardInterrupt:
            return self._finalize_setup_abort(esm, interrupted=True)
        except Exception as exc:
            self.logger.exception("Error rebuilding context during resume")
            return self._finalize_setup_abort(esm, exc=exc)

        return self._execute_managed_lifecycle(esm, system_prompt, resuming=already_prompted)

    def run(self, requirement: str) -> AgentResult:
        """Execute the complete agent lifecycle for a user coding requirement."""
        # Reset per-run caches and transient controls
        self._last_phase_history = []
        self._last_plan_text = ""
        self._last_run_id = ""
        self.control.reset()

        use_pav = self._should_use_pav(requirement)
        mode = "pav" if use_pav else "direct"
        esm = ExecutionStateManager.create(
            session_id=self.session_id,
            requirement=requirement,
            mode=mode,
            config=self.config,
            storage=self.storage,
            control=self.control,
        )
        esm.state.complexity = self._estimate_complexity(requirement)
        esm.transition(ExecutionStatus.INITIALIZING, trigger="begin_init")

        try:
            # 0. Create pre-task checkpoint for instant rollback / recovery
            checkpoint_id = self.git.create_checkpoint(
                description=f"pre-task: {requirement[:40]}"
            )
            esm.state.checkpoint_id = checkpoint_id
            if checkpoint_id:
                try:
                    self.storage.save_checkpoint(
                        checkpoint_id, self.session_id, f"pre-task: {requirement[:40]}"
                    )
                except Exception:
                    pass

            self.ui.info(f"Initializing task with provider: {self.ui.bold(self.provider.name)}")

            # 1. Analyze and build project context
            with self.ui.spinner("Analyzing project context..."):
                project_context = self.context.build(self.config.project_dir)

            system_prompt = self._build_system_prompt(project_context)

            if use_pav:
                self.ui.info(
                    f"[Reasoning Loop] Complexity: {esm.state.complexity} -> PAV mode active"
                )

            initial_phase = AgentPhase.PLAN.value if use_pav else "DIRECT"
            esm.transition(
                ExecutionStatus.RUNNING,
                trigger="init_complete",
                to_phase=initial_phase,
            )
        except KeyboardInterrupt:
            return self._finalize_setup_abort(esm, interrupted=True)
        except Exception as exc:
            self.logger.exception("Error initializing task execution")
            return self._finalize_setup_abort(esm, exc=exc)

        return self._execute_managed_lifecycle(esm, system_prompt, resuming=False)
