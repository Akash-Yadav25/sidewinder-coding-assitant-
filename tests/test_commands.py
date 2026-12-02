"""Unit tests for the SlashCommandHandler router and commands."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from coder_agent.agent import Agent
from coder_agent.commands import CommandResult, SlashCommandHandler
from coder_agent.config import Config
from coder_agent.types import TokenUsage
from coder_agent.ui import UI


def test_command_exit():
    agent = MagicMock()
    ui = UI(use_colors=False)
    cfg = Config()
    handler = SlashCommandHandler(agent, ui, cfg)

    res = handler.handle("/exit", TokenUsage(), None)
    assert res.handled
    assert res.should_exit

    res_q = handler.handle("quit", TokenUsage(), None)
    assert res_q.handled
    assert res_q.should_exit


def test_command_help(capsys):
    agent = MagicMock()
    ui = UI(use_colors=False)
    cfg = Config()
    handler = SlashCommandHandler(agent, ui, cfg)

    res = handler.handle("/help", TokenUsage(), None)
    assert res.handled
    assert not res.should_exit
    captured = capsys.readouterr()
    assert "Available Slash Commands" in captured.out


def test_command_diff(capsys):
    agent = MagicMock()
    agent.git.get_diff.return_value = "diff --git a/x.py b/x.py"
    ui = UI(use_colors=False)
    cfg = Config()
    handler = SlashCommandHandler(agent, ui, cfg)

    res = handler.handle("/diff", TokenUsage(), None)
    assert res.handled
    captured = capsys.readouterr()
    assert "Uncommitted Changes" in captured.out


def test_command_undo():
    agent = MagicMock()
    agent.git.restore_checkpoint.return_value = True
    ui = UI(use_colors=False)
    cfg = Config()
    handler = SlashCommandHandler(agent, ui, cfg)

    # Without checkpoint
    res_no = handler.handle("/undo", TokenUsage(), None)
    assert res_no.handled

    # With checkpoint
    res_with = handler.handle("/undo", TokenUsage(), "chk_123")
    assert res_with.handled
    agent.git.restore_checkpoint.assert_called_with("chk_123")


def test_command_commit():
    agent = MagicMock()
    agent.git.commit.return_value = True
    ui = UI(use_colors=False)
    cfg = Config()
    handler = SlashCommandHandler(agent, ui, cfg)

    res = handler.handle("/commit Test commit message", TokenUsage(), None)
    assert res.handled
    agent.git.commit.assert_called_with("Test commit message")


def test_command_cost(capsys):
    agent = MagicMock()
    ui = UI(use_colors=False)
    cfg = Config(provider="anthropic", model="claude-3-5-sonnet-20241022")
    handler = SlashCommandHandler(agent, ui, cfg)

    tokens = TokenUsage(input_tokens=1000, output_tokens=500)
    res = handler.handle("/cost", tokens, None)
    assert res.handled
    captured = capsys.readouterr()
    assert "Session Token & Cost Analytics" in captured.out


def test_command_model(capsys):
    agent = MagicMock()
    ui = UI(use_colors=False)
    cfg = Config(
        provider="anthropic",
        model="claude-3-5-sonnet-20241022",
        anthropic_api_key="sk-test-valid",
    )
    handler = SlashCommandHandler(agent, ui, cfg)

    # Inspect current model
    res_inspect = handler.handle("/model", TokenUsage(), None)
    assert res_inspect.handled
    captured = capsys.readouterr()
    assert "Active Model Settings" in captured.out

    # Switch model cleanly with valid credentials
    res_switch = handler.handle("/model claude-3-5-haiku-20241022", TokenUsage(), None)
    assert res_switch.handled
    assert cfg.model == "claude-3-5-haiku-20241022"


def test_command_model_credential_filter_and_context_index(
    tmp_path: Path, capsys, monkeypatch
):
    from coder_agent.storage.db import SessionStore

    for key in (
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
        "AWS_PROFILE",
        "AWS_DEFAULT_PROFILE",
        "AWS_BEARER_TOKEN_BEDROCK",
        "AWS_WEB_IDENTITY_TOKEN_FILE",
        "ANTHROPIC_API_KEY",
        "AZURE_OPENAI_ENDPOINT",
        "AZURE_OPENAI_API_KEY",
        "OLLAMA_BASE_URL",
        "OLLAMA_API_KEY",
        "CODER_AGENT_OLLAMA_MODEL",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(
        "coder_agent.providers.registry._has_boto3_credentials", lambda region: False
    )
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://demo.openai.azure.com")
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "az-key")

    (tmp_path / "mod.py").write_text("def compute(): return 1\n", encoding="utf-8")
    (tmp_path / "test_mod.py").write_text(
        "from mod import compute\ndef test_c(): assert compute() == 1\n", encoding="utf-8"
    )
    store = SessionStore(tmp_path)
    store.set_memory("verified_test_command", "pytest -q")

    agent = MagicMock()
    agent.storage = store
    agent.messages = []
    ui = UI(use_colors=False)
    cfg = Config(project_dir=str(tmp_path), provider="bedrock", model="anthropic.claude-sonnet-4-20250514-v1:0")
    handler = SlashCommandHandler(agent, ui, cfg)

    # /model shows Bedrock missing credentials explicitly & filters suggestions to azure
    res_list = handler.handle("/model", TokenUsage(), None)
    assert res_list.handled
    out_list = capsys.readouterr().out
    assert "[missing credentials]" in out_list
    assert "Default provider 'bedrock' is missing required credentials" in out_list
    assert "azure     :" in out_list or "azure " in out_list
    assert "anthropic :" not in out_list

    # Attempting to switch to unconfigured provider preserves current config state
    res_bad = handler.handle("/model anthropic:claude-sonnet-4-20250514", TokenUsage(), None)
    assert res_bad.handled
    out_bad = capsys.readouterr().out
    assert "missing required credentials" in out_bad
    assert cfg.provider == "bedrock"

    # Switching to configured azure provider succeeds
    res_good = handler.handle("/model azure", TokenUsage(), None)
    assert res_good.handled
    assert cfg.provider == "azure"
    assert cfg.model == "gpt-4o"

    # /context & /index output diagnostics cleanly
    assert handler.handle("/context", TokenUsage(), None).handled
    ctx_out = capsys.readouterr().out
    assert "Repository Context & Budget Status:" in ctx_out
    assert "pytest -q" in ctx_out

    assert handler.handle("/index", TokenUsage(), None).handled
    idx_out = capsys.readouterr().out
    assert "Incremental Repository Index Status:" in idx_out
    assert "Discovered Tests  : 1" in idx_out


def test_command_history(capsys):
    agent = MagicMock()
    agent.messages = [
        {"role": "user", "content": "Write calculator function"},
        {"role": "assistant", "content": "Done creating function", "tool_calls": []},
    ]
    ui = UI(use_colors=False)
    cfg = Config()
    handler = SlashCommandHandler(agent, ui, cfg)

    res = handler.handle("/history", TokenUsage(), None)
    assert res.handled
    captured = capsys.readouterr()
    assert "Recent Conversation History" in captured.out
    assert "[User]" in captured.out
    assert "[Assistant]" in captured.out


def test_command_reset():
    agent = MagicMock()
    agent.messages = [{"role": "user", "content": "old"}]
    ui = UI(use_colors=False)
    cfg = Config()
    handler = SlashCommandHandler(agent, ui, cfg)

    res = handler.handle("/reset", TokenUsage(), None)
    assert res.handled
    assert len(agent.messages) == 0


def test_command_unhandled():
    agent = MagicMock()
    ui = UI(use_colors=False)
    cfg = Config()
    handler = SlashCommandHandler(agent, ui, cfg)

    res_unknown = handler.handle("/foobar", TokenUsage(), None)
    assert res_unknown.handled  # handled as unknown command message

    res_natural = handler.handle("create a new file named test.py", TokenUsage(), None)
    assert not res_natural.handled  # natural language coding request


def test_command_phase(capsys):
    agent = MagicMock()
    agent._last_phase_history = ["PLAN", "ACT-0", "VALIDATE-0"]
    ui = UI(use_colors=False)
    cfg = Config()
    handler = SlashCommandHandler(agent, ui, cfg)

    res = handler.handle("/phase", TokenUsage(), None)
    assert res.handled
    captured = capsys.readouterr()
    assert "Last Task Phase Progression" in captured.out
    assert "PLAN" in captured.out
    assert "VALIDATE-0" in captured.out


def test_command_plan(capsys):
    agent = MagicMock()
    agent._last_plan_text = "UNDERSTANDING: test plan"
    ui = UI(use_colors=False)
    cfg = Config()
    handler = SlashCommandHandler(agent, ui, cfg)

    res = handler.handle("/plan", TokenUsage(), None)
    assert res.handled
    captured = capsys.readouterr()
    assert "Last Generated Structured Plan" in captured.out
    assert "test plan" in captured.out


def test_command_reasoning(capsys):
    agent = MagicMock()
    ui = UI(use_colors=False)
    cfg = Config()
    handler = SlashCommandHandler(agent, ui, cfg)

    # 1. Inspect
    res_inspect = handler.handle("/reasoning", TokenUsage(), None)
    assert res_inspect.handled
    captured = capsys.readouterr()
    assert "Reasoning Mode:" in captured.out

    # 2. Set valid mode
    res_set = handler.handle("/reasoning always", TokenUsage(), None)
    assert res_set.handled
    assert cfg.reasoning_mode == "always"

    # 3. Set invalid mode
    res_invalid = handler.handle("/reasoning invalid_mode", TokenUsage(), None)
    assert res_invalid.handled
    captured_inv = capsys.readouterr()
    assert "Invalid reasoning mode" in captured_inv.out


def test_command_runs_and_resume(tmp_path: Path, capsys):
    from coder_agent.cli import parse_args
    from coder_agent.storage import ExecutionRunRecord, SessionStore
    from coder_agent.types import AgentResult

    store = SessionStore(tmp_path)
    sid = store.create_session(session_id="sess_cmd")
    store.upsert_execution_run(
        ExecutionRunRecord(
            run_id="run_cmd_1",
            session_id=sid,
            requirement="Implement parser fix",
            mode="pav",
            status="paused",
            current_phase="ACT",
            cycle=0,
            total_iterations=2,
            input_tokens=150,
            output_tokens=50,
            total_cost_usd=0.0012,
            state_json="{}",
        )
    )

    agent = MagicMock()
    agent.session_id = sid
    agent.storage = store
    agent.resume.return_value = AgentResult(
        success=True,
        summary="Completed resumed run",
        checkpoint_id="chk_resumed",
        total_tokens=TokenUsage(200, 75),
        run_id="run_cmd_1",
        termination_status="completed",
    )

    ui = UI(use_colors=False)
    cfg = Config(project_dir=str(tmp_path), max_execution_seconds=300.0, max_run_tokens=50000)
    handler = SlashCommandHandler(agent, ui, cfg)

    res_runs = handler.handle("/runs", TokenUsage(), None)
    assert res_runs.handled
    out_runs = capsys.readouterr().out
    assert "run_cmd_1" in out_runs
    assert "[paused]" in out_runs

    res_cfg = handler.handle("/config", TokenUsage(), None)
    assert res_cfg.handled
    out_cfg = capsys.readouterr().out
    assert "Max Run Tokens:" in out_cfg
    assert "50,000" in out_cfg

    res_resume = handler.handle("/resume run_cmd_1", TokenUsage(), None)
    assert res_resume.handled
    assert res_resume.new_checkpoint_id == "chk_resumed"
    assert res_resume.tokens_used == TokenUsage(200, 75)
    agent.resume.assert_called_once_with("run_cmd_1")

    # Verify CLI flags parse cleanly
    ns = parse_args(
        [
            "--max-time",
            "120",
            "--max-token-budget",
            "20000",
            "--max-cost",
            "1.5",
            "--completion-policy",
            "strict",
            "--interrupt-behavior",
            "cancel",
        ]
    )
    assert ns.max_execution_seconds == 120.0
    assert ns.max_run_tokens == 20000
    assert ns.max_cost_usd == 1.5
    assert ns.completion_policy == "strict"
    assert ns.interrupt_behavior == "cancel"
