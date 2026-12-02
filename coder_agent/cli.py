"""Command-Line Interface entry point for Coder Agent."""

from __future__ import annotations

import argparse
import sys

from coder_agent import __version__
from coder_agent.agent import Agent
from coder_agent.config import load_config
from coder_agent.context import ContextBuilder
from coder_agent.interactive import start_interactive
from coder_agent.logger import setup_logger
from coder_agent.providers import create_provider
from coder_agent.providers.registry import DEFAULT_REGISTRY
from coder_agent.safety import SafetyGuard
from coder_agent.storage.db import SessionStore
from coder_agent.tools import ToolRegistry
from coder_agent.ui import UI


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments using standard argparse."""
    parser = argparse.ArgumentParser(
        prog="coder-agent",
        description="Sidewinder Coding Assistant — autonomous AI coding CLI to inspect codebases, implement changes, and verify with tests.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  coder-agent "Fix the pagination bug in api/routes.py"
  coder-agent -i
  coder-agent -p bedrock -m anthropic.claude-sonnet-4-20250514-v1:0 "Add unit tests"
  coder-agent -p azure -m gpt-4o "Refactor logger to use structured JSON"
  coder-agent -p ollama -m qwen3 "Implement healthcheck endpoint"
        """,
    )

    parser.add_argument(
        "requirement",
        nargs="?",
        help="Natural language coding requirement to execute directly",
    )
    parser.add_argument(
        "-i",
        "--interactive",
        action="store_true",
        help="Start interactive REPL mode for multi-turn sessions",
    )
    parser.add_argument(
        "--resume",
        nargs="?",
        const="latest",
        help="Resume prior session by session ID or latest (default: latest)",
    )
    parser.add_argument(
        "-p",
        "--provider",
        choices=["anthropic", "bedrock", "azure", "ollama"],
        help="LLM provider: bedrock (default), anthropic, azure, or ollama",
    )
    parser.add_argument(
        "-m",
        "--model",
        help="Model ID or deployment name (e.g. claude-sonnet-4-20250514, gpt-4o, qwen3)",
    )
    parser.add_argument(
        "--approval",
        choices=["always", "destructive", "never"],
        help="Approval mode: destructive (default), always, or never",
    )
    parser.add_argument(
        "--project-dir",
        default=".",
        help="Target project directory (default: current directory)",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        help="Maximum loop iterations per requirement (default: 40)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        help="Maximum tokens per LLM completion (default: 8192)",
    )
    parser.add_argument(
        "--log-level",
        choices=["debug", "info", "warn", "error"],
        default="info",
        help="Logging verbosity written to stderr (default: info)",
    )
    parser.add_argument(
        "--reasoning",
        dest="reasoning_mode",
        choices=["auto", "always", "never"],
        help="Reasoning loop mode: auto (default), always, or never",
    )
    parser.add_argument(
        "--max-replan-cycles",
        type=int,
        help="Maximum Plan->Act->Validate retry cycles (default: 3)",
    )
    parser.add_argument(
        "--max-time",
        dest="max_execution_seconds",
        type=float,
        help="Maximum active execution time per run in seconds",
    )
    parser.add_argument(
        "--max-token-budget",
        dest="max_run_tokens",
        type=int,
        help="Maximum cumulative tokens (input+output) per run",
    )
    parser.add_argument(
        "--max-cost",
        dest="max_cost_usd",
        type=float,
        help="Maximum estimated USD expenditure per run",
    )
    parser.add_argument(
        "--completion-policy",
        choices=["standard", "strict"],
        help="Completion verification policy: standard (default) or strict",
    )
    parser.add_argument(
        "--interrupt-behavior",
        choices=["pause", "cancel"],
        help="First Ctrl+C behavior during execution: pause (default) or cancel",
    )
    parser.add_argument(
        "-v",
        "--version",
        action="version",
        version=f"coder-agent {__version__}",
    )

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Main CLI execution flow."""
    args = parse_args(argv)
    ui = UI()

    # Load configuration
    config = load_config(vars(args))
    logger = setup_logger(config.log_level)

    # Validate active/default provider credentials explicitly upfront
    cred_status = DEFAULT_REGISTRY.validate_provider_credentials(config.provider, config)
    if not cred_status.available:
        is_default = getattr(config, "provider_source", "default") == "default"
        ui.error(
            DEFAULT_REGISTRY.format_missing_credentials_error(
                cred_status, config=config, is_default_provider=is_default
            )
        )
        return 1

    # Initialize Provider
    try:
        provider = create_provider(config)
    except Exception as e:
        ui.error(f"Configuration error: {e}")
        return 1

    # Initialize core subsystems
    safety = SafetyGuard(config)
    context = ContextBuilder(config)
    tools = ToolRegistry(
        project_dir=config.project_dir,
        safety=safety,
        ui=ui,
        config=config,
    )

    # Resolve resume session or run_id if requested
    storage = SessionStore(config.project_dir)
    resume_session_id: str | None = None
    resume_run_id: str | None = None
    if args.resume:
        if args.resume == "latest":
            resume_session_id = storage.get_latest_session_id()
            if not resume_session_id:
                ui.warning("No prior session found to resume. Starting new session.")
        else:
            run_rec = storage.get_execution_run(args.resume)
            if run_rec is not None:
                resume_run_id = run_rec.run_id
                resume_session_id = run_rec.session_id
            else:
                resume_session_id = args.resume

    # Direct non-interactive resumption of an explicit run_id
    if resume_run_id and not args.interactive and not args.requirement:
        agent = Agent(
            provider=provider,
            tools=tools,
            context=context,
            safety=safety,
            config=config,
            ui=ui,
            logger=logger,
            session_id=resume_session_id,
            storage=storage,
        )
        result = agent.resume(resume_run_id)
        return 0 if result.success else 1

    # Dispatch to interactive mode or direct execution
    if args.interactive or not args.requirement:
        return start_interactive(
            config=config,
            provider=provider,
            tools=tools,
            context=context,
            safety=safety,
            ui=ui,
            logger=logger,
            session_id=resume_session_id,
        )
    else:
        agent = Agent(
            provider=provider,
            tools=tools,
            context=context,
            safety=safety,
            config=config,
            ui=ui,
            logger=logger,
            session_id=resume_session_id,
        )
        if resume_session_id:
            prior_msgs = storage.get_session_messages(resume_session_id)
            if prior_msgs:
                agent.messages = prior_msgs
                ui.info(f"Resumed session {resume_session_id} ({len(prior_msgs)} messages loaded)")

        result = agent.run(args.requirement)
        return 0 if result.success else 1


if __name__ == "__main__":
    sys.exit(main())
