"""Tests for interactive multi-line input handling."""

from unittest.mock import MagicMock, patch
import pytest

from coder_agent.interactive import InteractiveInputSession, read_multiline_input
from coder_agent.ui import UI
from prompt_toolkit.completion import CompleteEvent
from prompt_toolkit.document import Document


@pytest.fixture
def mock_ui():
    return UI(use_colors=False)


def test_read_multiline_single_line_then_blank(mock_ui):
    with patch("builtins.input", side_effect=["Fix the calculator", ""]):
        result = read_multiline_input("prompt> ", mock_ui)
        assert result == "Fix the calculator"


def test_read_multiline_multiple_lines_then_blank(mock_ui):
    with patch("builtins.input", side_effect=["Line 1", "Line 2", "Line 3", ""]):
        result = read_multiline_input("prompt> ", mock_ui)
        assert result == "Line 1\nLine 2\nLine 3"


def test_read_multiline_ctrl_d_on_continuation(mock_ui):
    with patch("builtins.input", side_effect=["First line", "Second line", EOFError]):
        result = read_multiline_input("prompt> ", mock_ui)
        assert result == "First line\nSecond line"


def test_read_multiline_empty_first_line(mock_ui):
    with patch("builtins.input", side_effect=[""]):
        result = read_multiline_input("prompt> ", mock_ui)
        assert result == ""


def test_read_multiline_eof_on_first_line(mock_ui):
    with patch("builtins.input", side_effect=EOFError):
        with pytest.raises(EOFError):
            read_multiline_input("prompt> ", mock_ui)


def test_read_multiline_slash_command_immediate(mock_ui):
    # Should not call input a second time
    with patch("builtins.input", side_effect=["/diff"]):
        result = read_multiline_input("prompt> ", mock_ui)
        assert result == "/diff"


def test_read_multiline_slash_command_with_args(mock_ui):
    with patch("builtins.input", side_effect=["/commit initial setup"]):
        result = read_multiline_input("prompt> ", mock_ui)
        assert result == "/commit initial setup"


def test_input_session_slash_commands_catalog(mock_ui):
    session = InteractiveInputSession(mock_ui)
    commands = session.SLASH_COMMANDS
    expected = [
        "/help", "/diff", "/undo", "/commit", "/compact", "/cost",
        "/model", "/context", "/index", "/phase", "/plan", "/reasoning", "/runs", "/resume",
        "/history", "/reset", "/config", "/clear", "/exit", "/quit",
    ]
    for cmd in expected:
        assert cmd in commands
        assert len(commands[cmd]) > 0


def test_input_session_model_autocomplete_filtered_by_credentials(mock_ui, monkeypatch):
    from coder_agent.config import Config

    for var in (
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
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(
        "coder_agent.providers.registry._has_boto3_credentials", lambda region: False
    )
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://demo.openai.azure.com")
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "az-secret")

    cfg = Config(provider="bedrock")
    session = InteractiveInputSession(mock_ui, config=cfg)
    assert "/model azure:gpt-4o" in session.completer.words
    assert not any(w.startswith("/model anthropic:") for w in session.completer.words)
    assert not any(w.startswith("/model bedrock:") for w in session.completer.words)


def test_input_session_completer(mock_ui):
    session = InteractiveInputSession(mock_ui)
    doc = Document("/di", cursor_position=3)
    completions = list(session.completer.get_completions(doc, CompleteEvent()))
    texts = [c.text for c in completions]
    assert "/diff" in texts


def test_input_session_keybindings_configured(mock_ui):
    import prompt_toolkit.input.ansi_escape_sequences as aes
    from prompt_toolkit.keys import Keys

    # Verify Shift+Enter sequences are mapped to ControlJ
    assert aes.ANSI_SEQUENCES["\x1b[13;2u"] == Keys.ControlJ
    assert aes.ANSI_SEQUENCES["\x1b[27;2;13~"] == Keys.ControlJ

    session = InteractiveInputSession(mock_ui)
    kb = session._kb
    # Should have bindings registered
    bindings = kb.bindings
    assert len(bindings) >= 2


def test_input_session_tty_prompt_flow(mock_ui, monkeypatch):
    import sys
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)

    session = InteractiveInputSession(mock_ui)
    monkeypatch.setattr(session.session, "prompt", lambda *args, **kwargs: "Write unit tests for parser")

    result = session.prompt(token_count=1200)
    assert result == "Write unit tests for parser"

