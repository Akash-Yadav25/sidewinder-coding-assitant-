"""Unit tests for ModelRegistry, default Bedrock provider, and credential reporting."""

from __future__ import annotations

from pathlib import Path

import pytest

from coder_agent.cli import main as cli_main
from coder_agent.config import DEFAULT_MODELS, Config, load_config
from coder_agent.providers.ollama_provider import OllamaProvider
from coder_agent.providers.registry import DEFAULT_PROVIDER, DEFAULT_REGISTRY


def _clear_provider_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "CODER_AGENT_PROVIDER",
        "CODER_AGENT_MODEL",
        "CODER_AGENT_BEDROCK_MODEL",
        "CODER_AGENT_ANTHROPIC_MODEL",
        "CODER_AGENT_AZURE_MODEL",
        "CODER_AGENT_OLLAMA_MODEL",
        "ANTHROPIC_API_KEY",
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
        "AWS_PROFILE",
        "AWS_DEFAULT_PROFILE",
        "AWS_BEARER_TOKEN_BEDROCK",
        "AWS_WEB_IDENTITY_TOKEN_FILE",
        "AZURE_OPENAI_ENDPOINT",
        "AZURE_OPENAI_API_KEY",
        "OLLAMA_BASE_URL",
        "OLLAMA_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)


class TestModelRegistry:
    def test_bedrock_is_default_provider(self):
        assert DEFAULT_PROVIDER == "bedrock"
        assert Config().provider == "bedrock"
        assert DEFAULT_REGISTRY.resolve_model_for_provider("bedrock") == DEFAULT_MODELS["bedrock"]

    def test_context_window_and_pricing_resolution(self):
        cap = DEFAULT_REGISTRY.get_model("bedrock", DEFAULT_MODELS["bedrock"])
        assert cap.context_window == 200_000
        assert cap.supports_tools is True
        assert DEFAULT_REGISTRY.get_pricing("bedrock", cap.model_id) == (3.00, 15.00)

        azure_cap = DEFAULT_REGISTRY.get_model("azure", "gpt-4o-mini")
        assert azure_cap.context_window == 128_000
        assert DEFAULT_REGISTRY.get_pricing("azure", "gpt-4o-mini") == (0.15, 0.60)

        local_cap = DEFAULT_REGISTRY.get_model("ollama", "custom-local-model")
        assert local_cap.context_window == 32_768
        assert DEFAULT_REGISTRY.get_pricing("ollama", "custom-local-model") == (0.0, 0.0)

    def test_filters_suggestions_by_available_credentials(self, monkeypatch: pytest.MonkeyPatch):
        _clear_provider_env(monkeypatch)
        monkeypatch.setattr(
            "coder_agent.providers.registry._has_boto3_credentials", lambda region: False
        )
        monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.openai.azure.com")
        monkeypatch.setenv("AZURE_OPENAI_API_KEY", "az-secret")

        cfg = Config(provider="bedrock")
        suggested = DEFAULT_REGISTRY.list_suggested_models(cfg, only_available=True)
        providers = {m.provider for m in suggested}
        assert providers == {"azure"}

        # Adding Bedrock static keys surfaces Bedrock + Azure, never Anthropic/Ollama
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIATEST")
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret")
        suggested_with_aws = DEFAULT_REGISTRY.list_suggested_models(cfg, only_available=True)
        assert {m.provider for m in suggested_with_aws} == {"bedrock", "azure"}

    def test_cli_reports_missing_default_bedrock_credentials_explicitly(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys
    ):
        monkeypatch.chdir(tmp_path)
        _clear_provider_env(monkeypatch)
        monkeypatch.setattr(
            "coder_agent.providers.registry._has_boto3_credentials", lambda region: False
        )
        # Even if Azure is configured, Bedrock must remain default and fail explicitly
        monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.openai.azure.com")
        monkeypatch.setenv("AZURE_OPENAI_API_KEY", "az-secret")

        exit_code = cli_main(["--project-dir", str(tmp_path), "Explain repo"])
        assert exit_code == 1
        captured = capsys.readouterr()
        combined = captured.err + captured.out
        assert "Default provider 'bedrock' is missing required credentials" in combined
        assert "AWS_ACCESS_KEY_ID" in combined
        assert "azure" in combined

    def test_ollama_provider_initializes_retry_config(self):
        p = OllamaProvider(Config(provider="ollama", ollama_base_url="http://localhost:11434/v1"))
        assert p.retry_config is not None

    def test_provider_specific_model_env_var(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
        monkeypatch.chdir(tmp_path)
        _clear_provider_env(monkeypatch)
        monkeypatch.setenv("CODER_AGENT_BEDROCK_MODEL", "anthropic.claude-opus-4-20250514-v1:0")
        cfg = load_config({})
        assert cfg.provider == "bedrock"
        assert cfg.model == "anthropic.claude-opus-4-20250514-v1:0"
