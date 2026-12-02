"""Configuration management for Coder Agent."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from coder_agent.providers.registry import (
    DEFAULT_MODELS,
    DEFAULT_PROVIDER,
    PROVIDER_MODEL_ENV_VARS,
)

DEFAULT_EXCLUDES = [
    "node_modules",
    ".git",
    "dist",
    "build",
    "__pycache__",
    ".venv",
    "venv",
    ".tox",
    ".mypy_cache",
    ".pytest_cache",
    "*.pyc",
    "*.pyo",
    ".DS_Store",
]


@dataclass
class Config:
    """Resolved configuration parameters."""

    # Active provider & model
    provider: str = DEFAULT_PROVIDER
    model: str = ""
    provider_source: str = "default"  # "cli" | "env" | "config_file" | "default"

    # Provider specific credentials & settings
    anthropic_api_key: str = ""

    aws_region: str = "us-east-1"
    aws_access_key_id: str = ""
    aws_secret_access_key: str = ""
    aws_session_token: str = ""

    azure_endpoint: str = ""
    azure_api_key: str = ""
    azure_api_version: str = "2024-10-01-preview"

    ollama_base_url: str = "http://localhost:11434/v1"

    # Execution limits & behavior
    max_tokens: int = 8192
    max_iterations: int = 40
    project_dir: str = "."
    approval_mode: str = "destructive"  # "always" | "destructive" | "never"
    exclude_patterns: list[str] = field(default_factory=lambda: list(DEFAULT_EXCLUDES))
    max_file_size: int = 102400  # 100KB
    max_context_files: int = 50
    log_level: str = "info"

    # Reasoning loop configuration
    max_replan_cycles: int = 3  # Max Plan->Act->Validate retry cycles
    reasoning_mode: str = "auto"  # "auto" | "always" | "never"
    complexity_threshold_words: int = 25  # Word count above which "auto" triggers PAV
    max_tool_output_chars: int = 6000  # Truncate tool output beyond this

    # Execution-state guardrails & policy configuration
    max_execution_seconds: float | None = None  # Active wall-clock limit (None = unlimited)
    max_run_tokens: int | None = None  # Cumulative run token cap (None = unlimited)
    max_cost_usd: float | None = None  # Cumulative USD cap (None = unlimited)
    budget_warning_ratio: float = 0.8  # Emit soft warning once ratio is reached
    repeat_tool_warn_threshold: int = 2  # Identical repeats before corrective nudge
    repeat_tool_abort_threshold: int = 4  # Identical repeats before LOOP_DETECTED abort
    completion_policy: str = "standard"  # "standard" | "strict"
    enforce_phase_tool_policy: bool = True  # Enforce read-only tools in PLAN/DIAGNOSE/VALIDATE
    interrupt_behavior: str = "pause"  # "pause" | "cancel" on first Ctrl+C


def _first_present(*values: Any) -> Any:
    """Return the first non-None and non-empty-string configuration value."""
    for v in values:
        if v is not None and v != "":
            return v
    return None


def _load_dotenv_if_present(env_path: Path) -> None:
    """Simple stdlib parser for .env files without external dependencies."""
    if not env_path.is_file():
        return
    try:
        content = env_path.read_text(encoding="utf-8")
        for line in content.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" in line:
                key, val = line.split("=", 1)
                key = key.strip()
                val = val.strip().strip("'\"")
                if key and key not in os.environ:
                    os.environ[key] = val
    except Exception:
        pass


def load_config(cli_args: dict[str, Any] | None = None) -> Config:
    """Merge configuration from defaults, .env, .coder-agent.json, env vars, and CLI flags."""
    cli_args = cli_args or {}

    # 1. Project Directory determines where we search for .env and .coder-agent.json
    project_dir_arg = cli_args.get("project_dir") or os.environ.get("CODER_AGENT_PROJECT_DIR") or "."
    project_path = Path(project_dir_arg).resolve()

    # Load .env if present in current dir or project dir
    _load_dotenv_if_present(Path(".env"))
    if project_path != Path(".").resolve():
        _load_dotenv_if_present(project_path / ".env")

    # 2. Check for .coder-agent.json in current or project dir
    file_cfg: dict[str, Any] = {}
    config_paths = [Path(".coder-agent.json"), project_path / ".coder-agent.json"]
    for cp in config_paths:
        if cp.is_file():
            try:
                file_cfg = json.loads(cp.read_text(encoding="utf-8"))
                break
            except Exception:
                pass

    # 3. Resolve Provider (preserve AWS Bedrock as default)
    if cli_args.get("provider"):
        provider = str(cli_args["provider"]).lower()
        provider_source = "cli"
    elif os.environ.get("CODER_AGENT_PROVIDER"):
        provider = os.environ["CODER_AGENT_PROVIDER"].lower()
        provider_source = "env"
    elif file_cfg.get("provider"):
        provider = str(file_cfg["provider"]).lower()
        provider_source = "config_file"
    else:
        provider = DEFAULT_PROVIDER
        provider_source = "default"

    # 4. Resolve Model
    provider_env_model_key = PROVIDER_MODEL_ENV_VARS.get(provider, "")
    provider_env_model = os.environ.get(provider_env_model_key) if provider_env_model_key else None
    model = (
        cli_args.get("model")
        or os.environ.get("CODER_AGENT_MODEL")
        or provider_env_model
        or file_cfg.get("model")
        or DEFAULT_MODELS.get(provider, DEFAULT_MODELS[DEFAULT_PROVIDER])
    )

    # 5. Approval mode
    approval_mode = (
        cli_args.get("approval")
        or cli_args.get("approval_mode")
        or os.environ.get("CODER_AGENT_APPROVAL")
        or file_cfg.get("approval_mode")
        or "destructive"
    ).lower()

    # 6. Log level
    log_level = (
        cli_args.get("log_level")
        or os.environ.get("CODER_AGENT_LOG_LEVEL")
        or file_cfg.get("log_level")
        or "info"
    ).lower()

    # 7. Max limits
    max_tokens = int(
        cli_args.get("max_tokens")
        or os.environ.get("CODER_AGENT_MAX_TOKENS")
        or file_cfg.get("max_tokens")
        or 8192
    )
    max_iterations = int(
        cli_args.get("max_iterations")
        or os.environ.get("CODER_AGENT_MAX_ITERATIONS")
        or file_cfg.get("max_iterations")
        or 40
    )
    max_file_size = int(file_cfg.get("max_file_size") or 102400)
    max_context_files = int(file_cfg.get("max_context_files") or 50)
    exclude_patterns = file_cfg.get("exclude_patterns") or list(DEFAULT_EXCLUDES)

    # 8. Provider Credentials & Endpoints
    anthropic_api_key = (
        cli_args.get("anthropic_api_key")
        or os.environ.get("ANTHROPIC_API_KEY")
        or file_cfg.get("anthropic_api_key")
        or ""
    )

    aws_region = (
        cli_args.get("aws_region")
        or os.environ.get("AWS_REGION")
        or os.environ.get("AWS_DEFAULT_REGION")
        or file_cfg.get("aws_region")
        or "us-east-1"
    )
    aws_access_key_id = (
        os.environ.get("AWS_ACCESS_KEY_ID")
        or file_cfg.get("aws_access_key_id")
        or ""
    )
    aws_secret_access_key = (
        os.environ.get("AWS_SECRET_ACCESS_KEY")
        or file_cfg.get("aws_secret_access_key")
        or ""
    )
    aws_session_token = (
        os.environ.get("AWS_SESSION_TOKEN")
        or file_cfg.get("aws_session_token")
        or ""
    )

    azure_endpoint = (
        cli_args.get("azure_endpoint")
        or os.environ.get("AZURE_OPENAI_ENDPOINT")
        or file_cfg.get("azure_endpoint")
        or ""
    )
    azure_api_key = (
        cli_args.get("azure_api_key")
        or os.environ.get("AZURE_OPENAI_API_KEY")
        or file_cfg.get("azure_api_key")
        or ""
    )
    azure_api_version = (
        cli_args.get("azure_api_version")
        or os.environ.get("AZURE_OPENAI_API_VERSION")
        or file_cfg.get("azure_api_version")
        or "2024-10-01-preview"
    )

    ollama_base_url = (
        cli_args.get("ollama_base_url")
        or os.environ.get("OLLAMA_BASE_URL")
        or file_cfg.get("ollama_base_url")
        or "http://localhost:11434/v1"
    )

    # 9. Reasoning loop settings
    max_replan_cycles = int(
        cli_args.get("max_replan_cycles")
        or os.environ.get("CODER_AGENT_MAX_REPLAN_CYCLES")
        or file_cfg.get("max_replan_cycles")
        or 3
    )
    reasoning_mode = (
        cli_args.get("reasoning_mode")
        or os.environ.get("CODER_AGENT_REASONING_MODE")
        or file_cfg.get("reasoning_mode")
        or "auto"
    ).lower()
    complexity_threshold_words = int(
        cli_args.get("complexity_threshold_words")
        or os.environ.get("CODER_AGENT_COMPLEXITY_THRESHOLD_WORDS")
        or file_cfg.get("complexity_threshold_words")
        or 25
    )
    max_tool_output_chars = int(
        cli_args.get("max_tool_output_chars")
        or os.environ.get("CODER_AGENT_MAX_TOOL_OUTPUT_CHARS")
        or file_cfg.get("max_tool_output_chars")
        or 6000
    )

    # 10. Execution-state guardrails & policy settings
    raw_max_exec = _first_present(
        cli_args.get("max_execution_seconds"),
        os.environ.get("CODER_AGENT_MAX_EXECUTION_SECONDS"),
        file_cfg.get("max_execution_seconds"),
    )
    max_execution_seconds = float(raw_max_exec) if raw_max_exec is not None else None

    raw_max_run_tokens = _first_present(
        cli_args.get("max_run_tokens"),
        os.environ.get("CODER_AGENT_MAX_RUN_TOKENS"),
        file_cfg.get("max_run_tokens"),
    )
    max_run_tokens = int(raw_max_run_tokens) if raw_max_run_tokens is not None else None

    raw_max_cost = _first_present(
        cli_args.get("max_cost_usd"),
        os.environ.get("CODER_AGENT_MAX_COST_USD"),
        file_cfg.get("max_cost_usd"),
    )
    max_cost_usd = float(raw_max_cost) if raw_max_cost is not None else None

    raw_warn_ratio = _first_present(
        cli_args.get("budget_warning_ratio"),
        file_cfg.get("budget_warning_ratio"),
    )
    budget_warning_ratio = float(raw_warn_ratio) if raw_warn_ratio is not None else 0.8

    raw_repeat_warn = _first_present(
        cli_args.get("repeat_tool_warn_threshold"),
        file_cfg.get("repeat_tool_warn_threshold"),
    )
    repeat_tool_warn_threshold = int(raw_repeat_warn) if raw_repeat_warn is not None else 2

    raw_repeat_abort = _first_present(
        cli_args.get("repeat_tool_abort_threshold"),
        file_cfg.get("repeat_tool_abort_threshold"),
    )
    repeat_tool_abort_threshold = int(raw_repeat_abort) if raw_repeat_abort is not None else 4

    completion_policy = str(
        _first_present(
            cli_args.get("completion_policy"),
            os.environ.get("CODER_AGENT_COMPLETION_POLICY"),
            file_cfg.get("completion_policy"),
            "standard",
        )
    ).lower()

    raw_enforce_policy = _first_present(
        cli_args.get("enforce_phase_tool_policy"),
        file_cfg.get("enforce_phase_tool_policy"),
    )
    enforce_phase_tool_policy = (
        bool(raw_enforce_policy) if raw_enforce_policy is not None else True
    )

    interrupt_behavior = str(
        _first_present(
            cli_args.get("interrupt_behavior"),
            os.environ.get("CODER_AGENT_INTERRUPT_BEHAVIOR"),
            file_cfg.get("interrupt_behavior"),
            "pause",
        )
    ).lower()

    return Config(
        provider=provider,
        model=model,
        provider_source=provider_source,
        anthropic_api_key=anthropic_api_key,
        aws_region=aws_region,
        aws_access_key_id=aws_access_key_id,
        aws_secret_access_key=aws_secret_access_key,
        aws_session_token=aws_session_token,
        azure_endpoint=azure_endpoint,
        azure_api_key=azure_api_key,
        azure_api_version=azure_api_version,
        ollama_base_url=ollama_base_url,
        max_tokens=max_tokens,
        max_iterations=max_iterations,
        project_dir=str(project_path),
        approval_mode=approval_mode,
        exclude_patterns=exclude_patterns,
        max_file_size=max_file_size,
        max_context_files=max_context_files,
        log_level=log_level,
        max_replan_cycles=max_replan_cycles,
        reasoning_mode=reasoning_mode,
        complexity_threshold_words=complexity_threshold_words,
        max_tool_output_chars=max_tool_output_chars,
        max_execution_seconds=max_execution_seconds,
        max_run_tokens=max_run_tokens,
        max_cost_usd=max_cost_usd,
        budget_warning_ratio=budget_warning_ratio,
        repeat_tool_warn_threshold=repeat_tool_warn_threshold,
        repeat_tool_abort_threshold=repeat_tool_abort_threshold,
        completion_policy=completion_policy,
        enforce_phase_tool_policy=enforce_phase_tool_policy,
        interrupt_behavior=interrupt_behavior,
    )
