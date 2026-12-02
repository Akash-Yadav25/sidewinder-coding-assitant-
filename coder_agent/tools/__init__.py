"""Tool registry and dispatcher for Coder Agent."""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

from coder_agent.mcp.registry import MCPRegistry
from coder_agent.tools import (
    code_dependencies,
    delete_file,
    edit_file,
    git_diff,
    list_directory,
    read_file,
    run_command,
    run_linter,
    run_tests,
    search_code,
    verify_output,
    write_file,
)
from coder_agent.tools.schemas import TOOL_DEFINITIONS
from coder_agent.types import ToolCall, ToolDefinition, ToolResult

if TYPE_CHECKING:
    from coder_agent.config import Config
    from coder_agent.safety import SafetyGuard
    from coder_agent.ui import UI


class ToolRegistry:
    """Manages and dispatches calls to workspace tools."""

    def __init__(self, project_dir: str, safety: SafetyGuard, ui: UI, config: Config):
        self.project_dir = project_dir
        self.safety = safety
        self.ui = ui
        self.config = config

        self._handlers: dict[str, Callable] = {
            "read_file": read_file.execute,
            "edit_file": edit_file.execute,
            "write_file": write_file.execute,
            "delete_file": delete_file.execute,
            "list_directory": list_directory.execute,
            "search_code": search_code.execute,
            "run_command": run_command.execute,
            "git_diff": git_diff.execute,
            "run_tests": run_tests.execute,
            "run_linter": run_linter.execute,
            "verify_output": verify_output.execute,
            "inspect_dependencies": code_dependencies.execute,
        }

        # Discover & register MCP tools if configured
        try:
            self.mcp = MCPRegistry(project_dir)
            self._handlers.update(self.mcp.handlers)
        except Exception:
            self.mcp = None

    def get_definitions(self, allowed_tools: set[str] | None = None) -> list[ToolDefinition]:
        """Return provider-agnostic definitions for registered tools, optionally filtered."""
        defs = list(TOOL_DEFINITIONS)
        if self.mcp:
            defs.extend(self.mcp.tool_definitions)
        if allowed_tools is not None:
            defs = [d for d in defs if d.name in allowed_tools]
        return defs

    def shutdown(self) -> None:
        """Cleanup any active background tool processes or MCP servers."""
        if self.mcp:
            self.mcp.shutdown()

    def execute(
        self,
        tool_call: ToolCall,
        allowed_tools: set[str] | None = None,
        timeout_override: float | None = None,
        runtime_context: dict | None = None,
    ) -> ToolResult:
        """Dispatch a tool call to its respective handler."""
        if allowed_tools is not None and tool_call.name not in allowed_tools:
            return ToolResult(
                tool_use_id=tool_call.id,
                content=(
                    f"Policy violation: Tool '{tool_call.name}' is not permitted "
                    "in the current execution phase."
                ),
                is_error=True,
            )

        handler = self._handlers.get(tool_call.name)
        if not handler:
            return ToolResult(
                tool_use_id=tool_call.id,
                content=f"Error: Unknown tool '{tool_call.name}'. Available: {list(self._handlers.keys())}",
                is_error=True,
            )

        input_args = dict(tool_call.input or {})
        if timeout_override is not None and tool_call.name in (
            "run_command",
            "run_tests",
            "verify_output",
        ):
            capped = max(1, int(timeout_override))
            existing_timeout = input_args.get("timeout")
            if isinstance(existing_timeout, (int, float)) and existing_timeout > 0:
                input_args["timeout"] = min(existing_timeout, capped)
            else:
                input_args["timeout"] = capped

        try:
            call_kwargs = {
                "input_args": input_args,
                "project_dir": self.project_dir,
                "safety": self.safety,
                "ui": self.ui,
                "config": self.config,
            }
            if tool_call.name in ("run_tests", "search_code") and runtime_context is not None:
                call_kwargs["runtime_context"] = runtime_context
            result: ToolResult = handler(**call_kwargs)
            result.tool_use_id = tool_call.id
            return result
        except Exception as e:
            return ToolResult(
                tool_use_id=tool_call.id,
                content=f"Error executing tool '{tool_call.name}': {e}",
                is_error=True,
            )
