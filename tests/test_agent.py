"""Unit tests for the core Agent loop and side-effect tracking."""

from __future__ import annotations

from pathlib import Path

from coder_agent.agent import Agent
from coder_agent.config import Config
from coder_agent.context import ContextBuilder
from coder_agent.safety import SafetyGuard
from coder_agent.tools import ToolRegistry
from coder_agent.types import AgentResult, ExecutionStatus, Message, TokenUsage, ToolCall, ToolResult
from coder_agent.ui import UI
from tests.conftest import MockProvider


class TestAgentLoop:
    def test_direct_conclusion_without_tools(
        self,
        test_config: Config,
        tool_registry: ToolRegistry,
        safety_guard: SafetyGuard,
        silent_ui: UI,
    ):
        mock_provider = MockProvider(
            responses=[
                Message(
                    role="assistant",
                    content="I have analyzed your request and no changes are necessary.",
                    stop_reason="end_turn",
                    usage=TokenUsage(input_tokens=100, output_tokens=20),
                )
            ]
        )
        context = ContextBuilder(test_config)
        agent = Agent(
            provider=mock_provider,
            tools=tool_registry,
            context=context,
            safety=safety_guard,
            config=test_config,
            ui=silent_ui,
        )

        result = agent.run("Check codebase health")
        assert result.success
        assert "no changes are necessary" in result.summary
        assert result.total_tokens.input_tokens == 100
        assert result.total_tokens.output_tokens == 20

    def test_agent_executes_tool_call_and_concludes(
        self,
        test_config: Config,
        tool_registry: ToolRegistry,
        safety_guard: SafetyGuard,
        silent_ui: UI,
        tmp_project: Path,
    ):
        mock_provider = MockProvider(
            responses=[
                # Turn 1: request read_file
                Message(
                    role="assistant",
                    content="Inspecting main.py",
                    tool_calls=[ToolCall(id="c1", name="read_file", input={"path": "main.py"})],
                    stop_reason="tool_use",
                ),
                # Turn 2: conclude
                Message(
                    role="assistant",
                    content="Finished reading main.py. All looks good.",
                    stop_reason="end_turn",
                ),
            ]
        )
        context = ContextBuilder(test_config)
        agent = Agent(
            provider=mock_provider,
            tools=tool_registry,
            context=context,
            safety=safety_guard,
            config=test_config,
            ui=silent_ui,
        )

        result = agent.run("Review main.py")
        assert result.success
        assert "Finished reading main.py" in result.summary
        # Verify provider received the tool results in turn 2
        assert len(mock_provider.call_history) == 2
        last_messages = mock_provider.call_history[1]["messages"]
        assert last_messages[-1]["role"] == "tool_results"
        assert last_messages[-1]["results"][0].tool_use_id == "c1"

    def test_agent_stops_at_max_iterations(
        self,
        test_config: Config,
        tool_registry: ToolRegistry,
        safety_guard: SafetyGuard,
        silent_ui: UI,
    ):
        test_config.max_iterations = 2
        # An infinite loop of tool calls
        infinite_responses = [
            Message(
                role="assistant",
                content="Step",
                tool_calls=[ToolCall(id=f"c_{i}", name="list_directory", input={"path": "."})],
                stop_reason="tool_use",
            )
            for i in range(5)
        ]
        mock_provider = MockProvider(responses=infinite_responses)
        context = ContextBuilder(test_config)
        agent = Agent(
            provider=mock_provider,
            tools=tool_registry,
            context=context,
            safety=safety_guard,
            config=test_config,
            ui=silent_ui,
        )

        result = agent.run("Loop forever")
        assert not result.success
        assert any("maximum limit" in err for err in result.errors)

    def test_agent_pav_loop_success(
        self,
        test_config: Config,
        tool_registry: ToolRegistry,
        safety_guard: SafetyGuard,
        silent_ui: UI,
    ):
        test_config.reasoning_mode = "always"
        mock_provider = MockProvider(
            responses=[
                # Turn 1: PLAN
                Message(
                    role="assistant",
                    content="<plan>\nUNDERSTANDING: Fix division\nAPPROACH: Add check\n</plan>",
                    stop_reason="end_turn",
                ),
                # Turn 2: ACT
                Message(
                    role="assistant",
                    content="Changes implemented successfully.",
                    stop_reason="end_turn",
                ),
                # Turn 3: VALIDATE
                Message(
                    role="assistant",
                    content="[PASS] Tests: 128 passed\n[PASS] Behavioral: returns 0 on divide by zero\nVALIDATION COMPLETE — ALL CHECKS PASSED",
                    stop_reason="end_turn",
                ),
            ]
        )
        context = ContextBuilder(test_config)
        agent = Agent(
            provider=mock_provider,
            tools=tool_registry,
            context=context,
            safety=safety_guard,
            config=test_config,
            ui=silent_ui,
        )

        result = agent.run("Fix the division logic")
        assert result.success
        assert result.phase_history == ["PLAN", "ACT-0", "VALIDATE-0"]
        assert len(result.validation_checks) == 2
        assert all(chk.passed for chk in result.validation_checks)
        assert "Fix division" in result.plan_text

    def test_agent_pav_loop_diagnose_and_replan(
        self,
        test_config: Config,
        tool_registry: ToolRegistry,
        safety_guard: SafetyGuard,
        silent_ui: UI,
    ):
        test_config.reasoning_mode = "always"
        test_config.max_replan_cycles = 2
        mock_provider = MockProvider(
            responses=[
                # 1. PLAN
                Message(role="assistant", content="<plan>Initial strategy</plan>", stop_reason="end_turn"),
                # 2. ACT-0
                Message(role="assistant", content="Did initial edit", stop_reason="end_turn"),
                # 3. VALIDATE-0 (fails)
                Message(role="assistant", content="[FAIL] Tests: division by zero unhandled\nVALIDATION FAILED", stop_reason="end_turn"),
                # 4. DIAGNOSE-1
                Message(role="assistant", content="<plan>Corrected strategy: check b == 0</plan>", stop_reason="end_turn"),
                # 5. ACT-1
                Message(role="assistant", content="Applied corrected fix", stop_reason="end_turn"),
                # 6. VALIDATE-1 (passes)
                Message(role="assistant", content="[PASS] Tests: passed\nVALIDATION COMPLETE — ALL CHECKS PASSED", stop_reason="end_turn"),
            ]
        )
        context = ContextBuilder(test_config)
        agent = Agent(
            provider=mock_provider,
            tools=tool_registry,
            context=context,
            safety=safety_guard,
            config=test_config,
            ui=silent_ui,
        )

        result = agent.run("Refactor division module")
        assert result.success
        assert result.replan_count == 1
        assert "DIAGNOSE-1" in result.phase_history
        assert "ACT-1" in result.phase_history
        assert "VALIDATE-1" in result.phase_history

    def test_agent_complexity_and_tool_truncation(
        self,
        test_config: Config,
        tool_registry: ToolRegistry,
        safety_guard: SafetyGuard,
        silent_ui: UI,
    ):
        agent = Agent(
            provider=MockProvider(),
            tools=tool_registry,
            context=ContextBuilder(test_config),
            safety=safety_guard,
            config=test_config,
            ui=silent_ui,
        )

        assert agent._estimate_complexity("simple typo") == "simple"
        assert agent._should_use_pav("simple typo") is False

        # Keyword trigger
        assert agent._should_use_pav("refactor authentication subsystem") is True
        assert agent._estimate_complexity("refactor authentication subsystem and migrate db") == "complex"

        # Long requirement trigger
        long_req = " ".join(["word"] * 30)
        assert agent._should_use_pav(long_req) is True

        # Tool output truncation
        short_out = "Short output"
        assert agent._truncate_tool_output(short_out) == short_out

        long_out = "X" * 10000
        truncated = agent._truncate_tool_output(long_out)
        assert len(truncated) < 10000
        assert "trimmed" in truncated

    def test_track_tool_side_effects_linter(
        self,
        test_config: Config,
        tool_registry: ToolRegistry,
        safety_guard: SafetyGuard,
        silent_ui: UI,
    ):
        agent = Agent(
            provider=MockProvider(),
            tools=tool_registry,
            context=ContextBuilder(test_config),
            safety=safety_guard,
            config=test_config,
            ui=silent_ui,
        )
        result = AgentResult(success=True, summary="")
        call = ToolCall(id="1", name="run_linter", input={"path": "."})
        res = ToolResult(tool_use_id="1", content="[ruff] ✅ No issues found", is_error=False)
        agent._track_tool_side_effects(call, res, result)

        assert len(result.commands_run) == 1
        assert result.commands_run[0]["command"] == "run_linter: ."
        assert result.commands_run[0]["exit_code"] == 0

    def test_run_resets_phase_and_plan_state(
        self,
        test_config: Config,
        tool_registry: ToolRegistry,
        safety_guard: SafetyGuard,
        silent_ui: UI,
    ):
        mock_provider = MockProvider(
            responses=[
                Message(role="assistant", content="Done task 1", stop_reason="end_turn"),
                Message(role="assistant", content="Done task 2", stop_reason="end_turn"),
            ]
        )
        agent = Agent(
            provider=mock_provider,
            tools=tool_registry,
            context=ContextBuilder(test_config),
            safety=safety_guard,
            config=test_config,
            ui=silent_ui,
        )
        agent._last_phase_history = ["STALE-PHASE"]
        agent._last_plan_text = "STALE PLAN"

        agent.run("Fix typo in file.py")
        assert agent._last_phase_history == []
        assert agent._last_plan_text == ""

    def test_pav_global_iteration_limit_and_phase_tool_gating(
        self,
        test_config: Config,
        tool_registry: ToolRegistry,
        safety_guard: SafetyGuard,
        silent_ui: UI,
        tmp_project: Path,
    ):
        test_config.reasoning_mode = "always"
        test_config.max_iterations = 3
        test_config.max_replan_cycles = 2

        # Turn 1 (PLAN): attempts forbidden write_file -> blocked by phase policy, then ends PLAN
        # Turn 2 (PLAN end_turn)
        # Turn 3 (ACT-0): calls read_file -> consumes iteration 3, so VALIDATE-0 stops at cap 3
        mock_provider = MockProvider(
            responses=[
                Message(
                    role="assistant",
                    content="Try edit in plan",
                    tool_calls=[
                        ToolCall(
                            id="bad_edit",
                            name="write_file",
                            input={"path": "pwn.py", "content": "x=1"},
                        )
                    ],
                    stop_reason="tool_use",
                ),
                Message(role="assistant", content="<plan>Safe plan</plan>", stop_reason="end_turn"),
                Message(role="assistant", content="Did edit", stop_reason="end_turn"),
                Message(role="assistant", content="[PASS] Tests", stop_reason="end_turn"),
            ]
        )
        agent = Agent(
            provider=mock_provider,
            tools=tool_registry,
            context=ContextBuilder(test_config),
            safety=safety_guard,
            config=test_config,
            ui=silent_ui,
        )

        result = agent.run("Refactor module cleanly")
        assert not result.success
        assert result.termination_status == "failed"
        assert result.termination_reason == "max_iterations"
        assert result.total_iterations == 3
        # Forbidden write_file in PLAN must NOT have created the file
        assert not (tmp_project / "pwn.py").exists()
        # PLAN LLM call should not even expose write_file definition
        plan_tool_names = {t.name for t in mock_provider.call_history[0]["tools"]}
        assert "write_file" not in plan_tool_names
        assert "read_file" in plan_tool_names

    def test_agent_stops_on_token_budget_and_preserves_valid_messages(
        self,
        test_config: Config,
        tool_registry: ToolRegistry,
        safety_guard: SafetyGuard,
        silent_ui: UI,
    ):
        test_config.max_run_tokens = 150
        mock_provider = MockProvider(
            responses=[
                Message(
                    role="assistant",
                    content="Need tool",
                    tool_calls=[ToolCall(id="t_over", name="read_file", input={"path": "main.py"})],
                    stop_reason="tool_use",
                    usage=TokenUsage(input_tokens=120, output_tokens=50),
                ),
            ]
        )
        agent = Agent(
            provider=mock_provider,
            tools=tool_registry,
            context=ContextBuilder(test_config),
            safety=safety_guard,
            config=test_config,
            ui=silent_ui,
        )
        result = agent.run("Check main.py")
        assert not result.success
        assert result.termination_status == "budget_exceeded"
        assert result.termination_reason == "token_budget_exceeded"
        # Ensure assistant tool_calls turn is matched by a synthetic tool_results turn
        assert agent.messages[-1]["role"] == "tool_results"
        assert agent.messages[-1]["results"][0].tool_use_id == "t_over"
        assert agent.messages[-1]["results"][0].is_error is True

    def test_agent_aborts_repeated_tool_loop(
        self,
        test_config: Config,
        tool_registry: ToolRegistry,
        safety_guard: SafetyGuard,
        silent_ui: UI,
    ):
        test_config.max_iterations = 10
        test_config.repeat_tool_warn_threshold = 2
        test_config.repeat_tool_abort_threshold = 3
        responses = [
            Message(
                role="assistant",
                content="Reading again",
                tool_calls=[ToolCall(id=f"r_{i}", name="read_file", input={"path": "main.py"})],
                stop_reason="tool_use",
            )
            for i in range(5)
        ]
        agent = Agent(
            provider=MockProvider(responses=responses),
            tools=tool_registry,
            context=ContextBuilder(test_config),
            safety=safety_guard,
            config=test_config,
            ui=silent_ui,
        )
        result = agent.run("Inspect main.py")
        assert not result.success
        assert result.termination_status == "loop_detected"
        assert result.termination_reason == "repeated_tool_loop"
        # Tier 1 nudge should have been injected on 2nd call before 3rd call aborted
        assert any(
            m.get("role") == "user" and "[Loop Guard Warning]" in str(m.get("content", ""))
            for m in agent.messages
        )
        # Last assistant tool_calls turn must be matched by tool_results
        assert agent.messages[-1]["role"] == "tool_results"

    def test_pause_and_resume_mid_pav_on_new_agent(
        self,
        test_config: Config,
        tool_registry: ToolRegistry,
        safety_guard: SafetyGuard,
        silent_ui: UI,
        tmp_project: Path,
    ):
        test_config.reasoning_mode = "always"
        test_config.max_iterations = 10

        class PausingMockProvider(MockProvider):
            def __init__(self, responses, control):
                super().__init__(responses)
                self.control = control

            def send_message(self, system, messages, tools):
                resp = super().send_message(system, messages, tools)
                # Trigger cooperative pause right as ACT-0 returns a tool call
                if len(self.call_history) == 2:
                    self.control.request_pause("Pause for human review")
                return resp

        from coder_agent.execution_state import ExecutionControl

        ctrl = ExecutionControl()
        pausing_provider = PausingMockProvider(
            responses=[
                # Turn 1: PLAN
                Message(
                    role="assistant",
                    content="<plan>Modify main.py cleanly</plan>",
                    stop_reason="end_turn",
                    usage=TokenUsage(50, 20),
                ),
                # Turn 2: ACT-0 tool call (pause fires here; completes tool batch cleanly then pauses)
                Message(
                    role="assistant",
                    content="Reading main.py first",
                    tool_calls=[ToolCall(id="c1", name="read_file", input={"path": "main.py"})],
                    stop_reason="tool_use",
                    usage=TokenUsage(80, 30),
                ),
            ],
            control=ctrl,
        )
        agent1 = Agent(
            provider=pausing_provider,
            tools=tool_registry,
            context=ContextBuilder(test_config),
            safety=safety_guard,
            config=test_config,
            ui=silent_ui,
            control=ctrl,
        )
        paused_res = agent1.run("Refactor module cleanly")
        assert not paused_res.success
        assert paused_res.termination_status == "paused"
        assert paused_res.termination_reason == "user_paused"
        assert paused_res.phase_history == ["PLAN", "ACT-0"]
        run_id = paused_res.run_id
        assert run_id

        # Resume on a brand-new Agent pointing at the same workspace SQLite store
        resume_provider = MockProvider(
            responses=[
                # Continues directly in ACT-0
                Message(
                    role="assistant",
                    content="Finished edit in ACT-0",
                    stop_reason="end_turn",
                    usage=TokenUsage(60, 25),
                ),
                # Proceeds to VALIDATE-0
                Message(
                    role="assistant",
                    content="[PASS] Tests: ok\nVALIDATION COMPLETE — ALL CHECKS PASSED",
                    stop_reason="end_turn",
                    usage=TokenUsage(40, 15),
                ),
            ]
        )
        agent2 = Agent(
            provider=resume_provider,
            tools=tool_registry,
            context=ContextBuilder(test_config),
            safety=safety_guard,
            config=test_config,
            ui=silent_ui,
            session_id=agent1.session_id,
        )
        resumed_res = agent2.resume(run_id)
        assert resumed_res.success
        assert resumed_res.termination_status == "completed"
        # Must NOT have re-run PLAN or duplicated ACT-0
        assert resumed_res.phase_history == ["PLAN", "ACT-0", "VALIDATE-0"]
        # Cumulative tokens preserved across pause/resume
        assert resumed_res.total_tokens.input_tokens == 230
        assert resumed_res.total_tokens.output_tokens == 90

    def test_cancel_during_plan_aborts_without_running_act(
        self,
        test_config: Config,
        tool_registry: ToolRegistry,
        safety_guard: SafetyGuard,
        silent_ui: UI,
    ):
        test_config.reasoning_mode = "always"
        from coder_agent.execution_state import ExecutionControl

        ctrl = ExecutionControl()

        class CancellingProvider(MockProvider):
            def stream_message(self, system, messages, tools):
                ctrl.request_cancel("Cancelled during plan")
                yield "partial plan..."
                raise KeyboardInterrupt

        agent = Agent(
            provider=CancellingProvider(),
            tools=tool_registry,
            context=ContextBuilder(test_config),
            safety=safety_guard,
            config=test_config,
            ui=silent_ui,
            control=ctrl,
        )
        result = agent.run("Refactor entire subsystem")
        assert not result.success
        assert result.termination_status == "cancelled"
        assert result.termination_reason == "user_cancelled"
        assert result.phase_history == ["PLAN"]

    def test_unexpected_exception_persists_failed_state(
        self,
        test_config: Config,
        tool_registry: ToolRegistry,
        safety_guard: SafetyGuard,
        silent_ui: UI,
    ):
        class CrashingProvider(MockProvider):
            def stream_message(self, system, messages, tools):
                raise RuntimeError("Boom: unexpected SDK crash")

        agent = Agent(
            provider=CrashingProvider(),
            tools=tool_registry,
            context=ContextBuilder(test_config),
            safety=safety_guard,
            config=test_config,
            ui=silent_ui,
        )
        result = agent.run("Fix typo")
        assert not result.success
        assert result.termination_status == "failed"
        assert result.termination_reason == "unexpected_exception"
        persisted = agent.storage.get_execution_run(result.run_id)
        assert persisted is not None
        assert persisted.status == "failed"
        assert persisted.termination_reason == "unexpected_exception"

    def test_crash_recovery_repairs_dangling_tool_calls_and_completes(
        self,
        test_config: Config,
        tool_registry: ToolRegistry,
        safety_guard: SafetyGuard,
        silent_ui: UI,
        tmp_project: Path,
    ):
        from coder_agent.execution_state import ExecutionState
        from coder_agent.storage import ExecutionRunRecord, SessionStore

        store = SessionStore(tmp_project)
        sid = store.create_session(provider="anthropic", model="claude-sonnet-4")
        store.save_message(sid, role="user", content="Refactor division cleanly")
        wm = store.save_message(
            sid,
            role="assistant",
            content="Running crashed tool",
            tool_calls=[ToolCall(id="orphan_tc", name="edit_file", input={"path": "main.py"})],
        )

        # Simulate hard crash: row stuck in 'running' during ACT-0 with watermark on assistant tool_calls
        crashed_state = ExecutionState(
            run_id="run_crashed_999",
            session_id=sid,
            requirement="Refactor division cleanly",
            mode="pav",
            status=ExecutionStatus.RUNNING,
            current_phase="ACT",
            cycle=0,
            total_iterations=3,
            plan_text="UNDERSTANDING: Fix division",
            phase_history=["PLAN", "ACT-0"],
            message_watermark_id=wm,
        )
        store.upsert_execution_run(
            ExecutionRunRecord(
                run_id="run_crashed_999",
                session_id=sid,
                requirement="Refactor division cleanly",
                mode="pav",
                status="running",
                current_phase="ACT",
                cycle=0,
                total_iterations=3,
                message_watermark_id=wm,
                state_json=crashed_state.to_json(),
            )
        )

        recovery_provider = MockProvider(
            responses=[
                # Turn 1 (continuing ACT-0 after synthetic tool_results repair)
                Message(role="assistant", content="Recovered and applied fix", stop_reason="end_turn"),
                # Turn 2 (VALIDATE-0)
                Message(
                    role="assistant",
                    content="[PASS] Tests: ok\nVALIDATION COMPLETE — ALL CHECKS PASSED",
                    stop_reason="end_turn",
                ),
            ]
        )
        agent = Agent(
            provider=recovery_provider,
            tools=tool_registry,
            context=ContextBuilder(test_config),
            safety=safety_guard,
            config=test_config,
            ui=silent_ui,
            session_id=sid,
            storage=store,
        )

        res = agent.resume()
        assert res.success
        assert res.run_id == "run_crashed_999"
        assert res.termination_status == "completed"
        assert res.phase_history == ["PLAN", "ACT-0", "VALIDATE-0"]

        # Verify MockProvider's first call received repaired tool_results matching orphan_tc
        first_call_msgs = recovery_provider.call_history[0]["messages"]
        assert first_call_msgs[-1]["role"] == "tool_results"
        assert first_call_msgs[-1]["results"][0].tool_use_id == "orphan_tc"
        assert first_call_msgs[-1]["results"][0].is_error is True

        # Verify audit trail includes detect_stale_on_load -> RECOVERING -> RUNNING -> COMPLETED
        transitions = store.get_execution_transitions("run_crashed_999")
        triggers = [t.trigger for t in transitions]
        assert "detect_stale_on_load" in triggers
        assert "resume_act" in triggers
        assert transitions[-1].to_status == "completed"

    def test_resume_context_failure_transitions_out_of_recovering(
        self,
        test_config: Config,
        tool_registry: ToolRegistry,
        safety_guard: SafetyGuard,
        silent_ui: UI,
        tmp_project: Path,
        monkeypatch,
    ):
        from coder_agent.execution_state import ExecutionState
        from coder_agent.storage import ExecutionRunRecord, SessionStore

        store = SessionStore(tmp_project)
        sid = store.create_session()
        state = ExecutionState(
            run_id="run_broken_resume",
            session_id=sid,
            requirement="Test recovery failure",
            mode="direct",
            status=ExecutionStatus.PAUSED,
        )
        store.upsert_execution_run(
            ExecutionRunRecord(
                run_id="run_broken_resume",
                session_id=sid,
                requirement="Test recovery failure",
                mode="direct",
                status="paused",
                state_json=state.to_json(),
            )
        )

        ctx = ContextBuilder(test_config)
        monkeypatch.setattr(ctx, "build", lambda _: (_ for _ in ()).throw(OSError("Disk error")))

        agent = Agent(
            provider=MockProvider(),
            tools=tool_registry,
            context=ctx,
            safety=safety_guard,
            config=test_config,
            ui=silent_ui,
            session_id=sid,
            storage=store,
        )
        res = agent.resume("run_broken_resume")
        assert not res.success
        assert res.termination_status == "failed"
        assert res.termination_reason == "unexpected_exception"
        persisted = store.get_execution_run("run_broken_resume")
        assert persisted is not None
        assert persisted.status == "failed"
