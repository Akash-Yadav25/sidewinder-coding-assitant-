"""Unit tests for ExecutionStateManager, budgets, loop detector, policies, and recovery."""

from __future__ import annotations

from pathlib import Path

import pytest

from coder_agent.config import Config
from coder_agent.execution_state import (
    CompletionEvaluator,
    ExecutionControl,
    ExecutionState,
    ExecutionStateManager,
    InvalidStateTransitionError,
    LoopDetector,
    ToolPhasePolicy,
)
from coder_agent.storage.db import SessionStore
from coder_agent.types import (
    AgentResult,
    ExecutionStatus,
    TerminationReason,
    TokenUsage,
    ToolCall,
    ToolDefinition,
    ValidationCheck,
)


class FakeClock:
    """Deterministic monotonic clock for active-time & pause testing."""

    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class TestStateMachineTransitions:
    def test_valid_lifecycle_and_sqlite_audit_trail(self, tmp_path: Path):
        store = SessionStore(tmp_path)
        sid = store.create_session(provider="anthropic", model="claude-sonnet-4")
        cfg = Config(project_dir=str(tmp_path))
        clock = FakeClock()

        mgr = ExecutionStateManager.create(
            session_id=sid,
            requirement="Implement parser",
            mode="pav",
            config=cfg,
            storage=store,
            clock_fn=clock,
        )
        assert mgr.state.status == ExecutionStatus.CREATED

        mgr.transition(ExecutionStatus.INITIALIZING, trigger="begin_init")
        mgr.transition(ExecutionStatus.RUNNING, trigger="init_complete", to_phase="PLAN")
        clock.advance(5.0)
        mgr.mark_phase("ACT", cycle=0)
        clock.advance(3.0)
        mgr.finalize(ExecutionStatus.COMPLETED, TerminationReason.SUCCESS, summary="Done")

        assert mgr.state.status == ExecutionStatus.COMPLETED
        assert mgr.state.status.is_terminal is True
        assert mgr.state.active_elapsed_seconds == pytest.approx(8.0)

        transitions = store.get_execution_transitions(mgr.state.run_id)
        assert len(transitions) == 4
        assert [t.to_status for t in transitions] == ["initializing", "running", "running", "completed"]
        assert transitions[2].to_phase == "ACT"

    def test_invalid_transitions_rejected(self, tmp_path: Path):
        cfg = Config(project_dir=str(tmp_path))
        mgr = ExecutionStateManager.create(
            session_id="s1",
            requirement="Fix bug",
            mode="direct",
            config=cfg,
        )
        mgr.transition(ExecutionStatus.INITIALIZING, trigger="begin_init", persist=False)
        mgr.transition(ExecutionStatus.RUNNING, trigger="init_complete", persist=False)
        mgr.finalize(ExecutionStatus.COMPLETED, TerminationReason.SUCCESS, summary="All good")

        with pytest.raises(InvalidStateTransitionError):
            mgr.transition(ExecutionStatus.RUNNING, trigger="illegal_reopen", persist=False)

        with pytest.raises(InvalidStateTransitionError):
            mgr.transition(ExecutionStatus.PAUSED, trigger="illegal_pause", persist=False)


class TestBudgetMonitor:
    def test_pause_time_excluded_from_execution_timeout(self, tmp_path: Path):
        store = SessionStore(tmp_path)
        sid = store.create_session()
        cfg = Config(project_dir=str(tmp_path), max_execution_seconds=10.0)
        clock = FakeClock(0.0)

        mgr = ExecutionStateManager.create(
            session_id=sid,
            requirement="Long task",
            mode="direct",
            config=cfg,
            storage=store,
            clock_fn=clock,
        )
        mgr.transition(ExecutionStatus.INITIALIZING, trigger="init")
        mgr.transition(ExecutionStatus.RUNNING, trigger="start")

        # 4s active
        clock.advance(4.0)
        d1, _ = mgr.before_turn()
        assert not d1.should_stop
        assert mgr.budget.remaining_seconds() == pytest.approx(6.0)

        # Pause for 100s — must NOT count against active_elapsed_seconds
        mgr.finalize(ExecutionStatus.PAUSED, TerminationReason.USER_PAUSED)
        clock.advance(100.0)

        resumed = ExecutionStateManager.load_for_recovery(
            store, mgr.state.run_id, cfg, clock_fn=clock
        )
        assert resumed is not None
        resumed.transition(ExecutionStatus.RUNNING, trigger="resume_ready")
        d2, _ = resumed.before_turn()
        assert not d2.should_stop
        assert resumed.budget.remaining_seconds() == pytest.approx(6.0)

        # 6 more active seconds triggers TIMED_OUT
        clock.advance(6.0)
        d3, _ = resumed.before_turn()
        assert d3.should_stop
        assert d3.target_status == ExecutionStatus.TIMED_OUT
        assert d3.reason == TerminationReason.EXECUTION_TIMEOUT

    def test_token_and_cost_budgets(self, tmp_path: Path):
        cfg = Config(
            project_dir=str(tmp_path),
            provider="anthropic",
            model="claude-sonnet-4-20250514",
            max_run_tokens=1000,
            max_cost_usd=0.05,
            budget_warning_ratio=0.8,
        )
        mgr = ExecutionStateManager.create("s1", "Task", "direct", cfg)
        mgr.transition(ExecutionStatus.INITIALIZING, trigger="init", persist=False)
        mgr.transition(ExecutionStatus.RUNNING, trigger="start", persist=False)

        # 850 tokens -> triggers 80% warning but does not stop
        d1, warns = mgr.record_llm_turn(TokenUsage(input_tokens=800, output_tokens=50))
        assert not d1.should_stop
        assert any("tokens" in w for w in warns)

        # Additional 200 tokens -> exceeds 1000 token budget
        d2, _ = mgr.record_llm_turn(TokenUsage(input_tokens=150, output_tokens=50))
        assert d2.should_stop
        assert d2.target_status == ExecutionStatus.BUDGET_EXCEEDED
        assert d2.reason == TerminationReason.TOKEN_BUDGET_EXCEEDED

        # Cost budget cap test
        cfg_cost = Config(
            project_dir=str(tmp_path),
            provider="anthropic",
            model="claude-sonnet-4-20250514",
            max_cost_usd=0.01,
        )
        mgr_cost = ExecutionStateManager.create("s2", "Task", "direct", cfg_cost)
        mgr_cost.transition(ExecutionStatus.INITIALIZING, trigger="init", persist=False)
        mgr_cost.transition(ExecutionStatus.RUNNING, trigger="start", persist=False)
        # 1M output tokens on Sonnet is $15 -> 1000 output tokens is $0.015 > $0.01
        d_cost, _ = mgr_cost.record_llm_turn(TokenUsage(input_tokens=0, output_tokens=1000))
        assert d_cost.should_stop
        assert d_cost.reason == TerminationReason.COST_BUDGET_EXCEEDED


class TestLoopDetector:
    def test_direct_repeats_warn_then_abort_and_reset_on_mutation(self, tmp_path: Path):
        cfg = Config(
            project_dir=str(tmp_path),
            repeat_tool_warn_threshold=2,
            repeat_tool_abort_threshold=4,
        )
        state = ExecutionState(run_id="r1", session_id="s1", requirement="req")
        detector = LoopDetector(state, cfg)

        read_call = ToolCall(id="1", name="read_file", input={"path": "main.py"})

        # 1st call -> ok
        act1, _ = detector.evaluate_next_call(read_call)
        assert act1 == "ok"
        detector.record_outcome(read_call, is_error=False)

        # 2nd identical call -> warn (Tier 1)
        act2, msg2 = detector.evaluate_next_call(read_call)
        assert act2 == "warn"
        assert msg2 is not None and "already been called" in msg2
        detector.record_outcome(read_call, is_error=False)

        # Successful edit advances mutation_epoch and clears repeat streak
        edit_call = ToolCall(id="e1", name="edit_file", input={"path": "main.py"})
        detector.record_outcome(edit_call, is_error=False)
        assert state.mutation_epoch == 1

        # Re-reading / re-testing after edit starts fresh at "ok"!
        act_after_edit, _ = detector.evaluate_next_call(read_call)
        assert act_after_edit == "ok"

        # Now hit abort threshold without any mutation
        detector.record_outcome(read_call, is_error=False)  # 1
        detector.record_outcome(read_call, is_error=False)  # 2
        detector.record_outcome(read_call, is_error=False)  # 3
        act_abort, msg_abort = detector.evaluate_next_call(read_call)  # 4th projected
        assert act_abort == "abort"
        assert "Repeated tool call" in (msg_abort or "")

    def test_alternating_cycle_detection(self, tmp_path: Path):
        cfg = Config(
            project_dir=str(tmp_path),
            repeat_tool_warn_threshold=2,
            repeat_tool_abort_threshold=4,
        )
        state = ExecutionState(run_id="r2", session_id="s1", requirement="req")
        detector = LoopDetector(state, cfg)

        call_a = ToolCall(id="a", name="read_file", input={"path": "a.py"})
        call_b = ToolCall(id="b", name="list_directory", input={"path": "."})

        # Sequence: A, B, A, B, A, B
        for seq_call in (call_a, call_b, call_a, call_b, call_a):
            detector.record_outcome(seq_call, is_error=False)

        act, msg = detector.evaluate_next_call(call_b)
        assert act == "abort"
        assert "Alternating repeated tool loop" in (msg or "")


class TestPoliciesAndControl:
    def test_tool_phase_policy_filters_correctly(self):
        defs = [
            ToolDefinition("read_file", "", {}),
            ToolDefinition("search_code", "", {}),
            ToolDefinition("write_file", "", {}),
            ToolDefinition("edit_file", "", {}),
            ToolDefinition("delete_file", "", {}),
            ToolDefinition("run_tests", "", {}),
            ToolDefinition("run_command", "", {}),
        ]
        plan_names = {d.name for d in ToolPhasePolicy.filter_definitions(defs, "PLAN")}
        assert plan_names == {"read_file", "search_code"}

        val_names = {d.name for d in ToolPhasePolicy.filter_definitions(defs, "VALIDATE")}
        assert val_names == {"read_file", "search_code", "run_tests", "run_command"}

        act_names = {d.name for d in ToolPhasePolicy.filter_definitions(defs, "ACT")}
        assert len(act_names) == len(defs)

    def test_completion_evaluator_standard_vs_strict(self, tmp_path: Path):
        state = ExecutionState(
            run_id="r1",
            session_id="s1",
            requirement="req",
            files_modified=["main.py"],
            verified_after_last_mutation=False,
            latest_verification_passed=None,
        )

        # Standard allows completion if no verification failed
        ok_std, errs_std, _ = CompletionEvaluator.evaluate(
            state, Config(project_dir=str(tmp_path), completion_policy="standard"), lambda r: []
        )
        assert ok_std and not errs_std

        # Standard blocks completion if post-edit verification failed
        state.verified_after_last_mutation = True
        state.latest_verification_passed = False
        ok_fail, errs_fail, reason_fail = CompletionEvaluator.evaluate(
            state, Config(project_dir=str(tmp_path), completion_policy="standard"), lambda r: []
        )
        assert not ok_fail
        assert reason_fail == TerminationReason.VERIFICATION_FAILED
        assert any("failed" in e.lower() for e in errs_fail)

        # Strict requires verification execution after last edit
        state.verified_after_last_mutation = False
        state.latest_verification_passed = None
        ok_strict, errs_strict, _ = CompletionEvaluator.evaluate(
            state, Config(project_dir=str(tmp_path), completion_policy="strict"), lambda r: []
        )
        assert not ok_strict
        assert any("Strict completion policy" in e for e in errs_strict)

    def test_execution_control_interruptible_wait(self):
        ctrl = ExecutionControl()
        ctrl.request_cancel("stop now")
        interrupted = ctrl.wait_interruptible(5.0)
        assert interrupted is True
        assert ctrl.is_cancelled() is True

    def test_repair_dangling_tool_calls_persists_synthetic_results(self, tmp_path: Path):
        store = SessionStore(tmp_path)
        sid = store.create_session()
        cfg = Config(project_dir=str(tmp_path))

        id_u = store.save_message(sid, role="user", content="Do task")
        id_a = store.save_message(
            sid,
            role="assistant",
            content="Calling two tools",
            tool_calls=[
                ToolCall(id="tc_1", name="read_file", input={"path": "a.py"}),
                ToolCall(id="tc_2", name="edit_file", input={"path": "b.py"}),
            ],
        )
        assert id_a > id_u

        mgr = ExecutionStateManager.create(sid, "Do task", "direct", cfg, storage=store)
        mgr.transition(ExecutionStatus.INITIALIZING, trigger="init")
        mgr.transition(ExecutionStatus.RUNNING, trigger="start")
        mgr.state.message_watermark_id = id_a
        mgr.persist_snapshot()

        msgs = store.get_session_messages(sid, max_message_id=id_a)
        repaired = mgr.repair_dangling_tool_calls(msgs)
        assert repaired is True
        assert len(msgs) == 3
        assert msgs[-1]["role"] == "tool_results"
        assert [r.tool_use_id for r in msgs[-1]["results"]] == ["tc_1", "tc_2"]
        assert all(r.is_error for r in msgs[-1]["results"])
        assert mgr.state.message_watermark_id > id_a

    def test_validate_blocks_completion_when_only_impacted_tests_ran(self, tmp_path: Path):
        cfg = Config(project_dir=str(tmp_path), completion_policy="standard")
        mgr = ExecutionStateManager.create("s_val", "Task", "pav", cfg)
        mgr.transition(ExecutionStatus.INITIALIZING, trigger="init")
        mgr.transition(ExecutionStatus.RUNNING, trigger="start")

        mgr.state.files_modified.append("main.py")
        mgr.loop_detector.record_outcome(
            ToolCall(id="e1", name="edit_file", input={"path": "main.py"}), is_error=False
        )
        # Passing impacted subset sets partial_tests_only_after_last_mutation
        mgr.loop_detector.record_outcome(
            ToolCall(id="t1", name="run_tests", input={}),
            is_error=False,
            test_scope="impacted",
        )
        assert mgr.state.partial_tests_only_after_last_mutation is True

        checks = [ValidationCheck(name="Tests", passed=True, output="ok", is_critical=True)]
        ok_partial, errs_partial, reason = CompletionEvaluator.evaluate(
            mgr.state, cfg, lambda r: [], validation_checks=checks
        )
        assert not ok_partial
        assert reason == TerminationReason.VERIFICATION_FAILED
        assert any("complete test suite" in e for e in errs_partial)

        # Running full suite clears the partial-only guard
        mgr.loop_detector.record_outcome(
            ToolCall(id="t2", name="run_tests", input={"scope": "full"}),
            is_error=False,
            test_scope="full",
        )
        assert mgr.state.partial_tests_only_after_last_mutation is False
        ok_full, errs_full, _ = CompletionEvaluator.evaluate(
            mgr.state, cfg, lambda r: [], validation_checks=checks
        )
        assert ok_full and not errs_full
