"""Unit & integration tests for prompts, lazy skills, task-aware context, and project memory."""

from __future__ import annotations

from pathlib import Path

from coder_agent.agent import Agent
from coder_agent.config import Config
from coder_agent.context import ContextBuilder
from coder_agent.prompts import build_system_prompt
from coder_agent.safety import SafetyGuard
from coder_agent.skills import SkillLoader
from coder_agent.storage.db import SessionStore
from coder_agent.tools import ToolRegistry
from coder_agent.types import Message, ToolCall
from coder_agent.ui import UI
from tests.conftest import MockProvider


def test_skill_loader_rules_and_lazy_activation(tmp_path: Path):
    (tmp_path / "SIDEWINDER.md").write_text("Always preserve backwards compatibility.", encoding="utf-8")
    rules_dir = tmp_path / ".coder-agent" / "rules"
    rules_dir.mkdir(parents=True)
    (rules_dir / "testing.md").write_text("Run pytest before finalizing.", encoding="utf-8")

    # Skill 1: Migration helper
    s1 = tmp_path / ".coder-agent" / "skills" / "db-migrate"
    s1.mkdir(parents=True)
    (s1 / "SKILL.md").write_text(
        "---\nname: db-migrate\ndescription: Safely upgrade database migrations\ntriggers: migration, schema\n---\n"
        "SECRET_MIGRATION_BODY_ONLY_WHEN_ACTIVATED\n",
        encoding="utf-8",
    )

    # Skill 2: Unrelated frontend deploy helper
    s2 = tmp_path / ".coder-agent" / "skills" / "ui-release"
    s2.mkdir(parents=True)
    (s2 / "SKILL.md").write_text(
        "---\nname: ui-release\ndescription: Publish frontend bundle to CDN\ntriggers: frontend, cdn\n---\n"
        "SECRET_FRONTEND_BODY\n",
        encoding="utf-8",
    )

    loader = SkillLoader(tmp_path)
    skills = loader.discover_skills()
    assert [s.name for s in skills] == ["db-migrate", "ui-release"]

    # Non-matching query exposes metadata index only (both bodies remain lazy)
    unmatched = loader.render_context(requirement="Fix typo in logger")
    assert "SIDEWINDER.md" in unmatched
    assert "db-migrate" in unmatched
    assert "ui-release" in unmatched
    assert "SECRET_MIGRATION_BODY_ONLY_WHEN_ACTIVATED" not in unmatched
    assert "SECRET_FRONTEND_BODY" not in unmatched

    # Matching query activates db-migrate while keeping ui-release lazy
    matched = loader.render_context(requirement="Update SQLite schema migration script")
    assert "SECRET_MIGRATION_BODY_ONLY_WHEN_ACTIVATED" in matched
    assert "SECRET_FRONTEND_BODY" not in matched


def test_context_builder_prioritization_memory_and_budget(tmp_path: Path):
    (tmp_path / "billing.py").write_text(
        "def calculate_invoice(amount):\n    return amount * 1.1\n", encoding="utf-8"
    )
    (tmp_path / "README.md").write_text("# Demo", encoding="utf-8")

    store = SessionStore(tmp_path)
    store.set_memory("verified_test_command", "pytest -q")

    cfg = Config(
        project_dir=str(tmp_path),
        provider="bedrock",
        model="anthropic.claude-sonnet-4-20250514-v1:0",
    )
    builder = ContextBuilder(cfg)
    assert builder._compute_repomap_budget(None) == 2400

    local_cfg = Config(project_dir=str(tmp_path), provider="ollama", model="deepseek-coder:6.7b")
    assert ContextBuilder(local_cfg)._compute_repomap_budget(None) == 800

    ctx = builder.build(
        str(tmp_path),
        requirement="Fix calculate_invoice rounding bug",
        storage=store,
    )
    assert "## Project Memory (Verified Conventions):" in ctx
    assert "pytest -q" in ctx
    assert "billing.py" in ctx


def test_agent_phase_prompt_filters_tools_and_saves_memory(tmp_path: Path):
    (tmp_path / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    (tmp_path / "test_calc.py").write_text(
        "from calc import add\ndef test_add():\n    assert add(1, 2) == 3\n",
        encoding="utf-8",
    )

    cfg = Config(
        project_dir=str(tmp_path),
        provider="bedrock",
        model="anthropic.claude-sonnet-4-20250514-v1:0",
        approval_mode="never",
        reasoning_mode="always",
    )
    ui = UI(use_colors=False)
    safety = SafetyGuard(cfg)
    tools = ToolRegistry(project_dir=str(tmp_path), safety=safety, ui=ui, config=cfg)
    store = SessionStore(tmp_path)

    provider = MockProvider(
        responses=[
            # PLAN turn
            Message(
                role="assistant",
                content="<plan>\nUNDERSTANDING: inspect\nSTEPS:\n  1. test\n</plan>",
                stop_reason="end_turn",
            ),
            # ACT turn
            Message(
                role="assistant",
                content="Implemented cleanly.",
                stop_reason="end_turn",
            ),
            # VALIDATE turn: runs full test suite then passes
            Message(
                role="assistant",
                content="Running full suite.",
                tool_calls=[ToolCall(id="val_t1", name="run_tests", input={})],
                stop_reason="tool_use",
            ),
            Message(
                role="assistant",
                content="[PASS] Tests: passed\nVALIDATION COMPLETE — ALL CHECKS PASSED",
                stop_reason="end_turn",
            ),
        ]
    )

    agent = Agent(
        provider=provider,
        tools=tools,
        context=ContextBuilder(cfg),
        safety=safety,
        config=cfg,
        ui=ui,
        storage=store,
    )
    res = agent.run("Verify calculator behavior thoroughly across modules")
    assert res.success

    # PLAN prompt must exclude mutating edit_file/write_file and include inspect_dependencies
    plan_system = provider.call_history[0]["system"]
    assert "`inspect_dependencies`:" in plan_system
    assert "- `edit_file`:" not in plan_system
    assert "- `write_file`:" not in plan_system

    # ACT prompt includes mutating tools cleanly
    act_system = provider.call_history[1]["system"]
    assert "- `edit_file`:" in act_system

    # Passing full-suite run_tests persists verified_test_command to SQLite project_memory
    assert store.get_memory("verified_test_command") == "run_tests (full suite)"
