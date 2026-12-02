"""Provider-agnostic tool definitions using JSON Schema."""

from __future__ import annotations

from coder_agent.types import ToolDefinition

TOOL_DEFINITIONS: list[ToolDefinition] = [
    ToolDefinition(
        name="read_file",
        description="Read the contents of a file in the workspace. Returns numbered lines. Can read an entire file or a specific line slice.",
        parameters={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative path to the file to read",
                },
                "start_line": {
                    "type": "integer",
                    "description": "Optional start line number (1-based)",
                },
                "end_line": {
                    "type": "integer",
                    "description": "Optional end line number (1-based, inclusive)",
                },
            },
            "required": ["path"],
        },
    ),
    ToolDefinition(
        name="edit_file",
        description="Make a targeted modification to an existing file by replacing old_text with new_text. old_text must match uniquely in the file (read file first to get exact context).",
        parameters={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative path to the file to edit",
                },
                "old_text": {
                    "type": "string",
                    "description": "Exact text chunk to replace in the file",
                },
                "new_text": {
                    "type": "string",
                    "description": "New replacement text chunk",
                },
            },
            "required": ["path", "old_text", "new_text"],
        },
    ),
    ToolDefinition(
        name="write_file",
        description="Create a new file or overwrite an existing file in the project directory. Creates parent directories if needed.",
        parameters={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative path to the file to write",
                },
                "content": {
                    "type": "string",
                    "description": "Complete new content to write to the file",
                },
            },
            "required": ["path", "content"],
        },
    ),
    ToolDefinition(
        name="delete_file",
        description="Delete a file from the workspace. Requires user confirmation.",
        parameters={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative path to the file to delete",
                },
            },
            "required": ["path"],
        },
    ),
    ToolDefinition(
        name="list_directory",
        description="Explore the project directory structure recursively, respecting ignored patterns like node_modules, .git, and virtual environments.",
        parameters={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative path of directory to list (default: '.')",
                },
                "max_depth": {
                    "type": "integer",
                    "description": "Maximum directory recursion depth (default: 3)",
                },
            },
        },
    ),
    ToolDefinition(
        name="search_code",
        description=(
            "Search repository code by regex pattern (default), ranked AST+BM25+graph hybrid search ('hybrid'), "
            "or AST symbol lookup ('symbol')."
        ),
        parameters={
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "description": "Regular expression pattern (in regex mode) or identifier/natural query (in hybrid/symbol mode)",
                },
                "mode": {
                    "type": "string",
                    "enum": ["regex", "hybrid", "symbol"],
                    "description": "Search mode: 'regex' (default), 'hybrid' (AST + identifier BM25 + dependency rank), or 'symbol' (AST definitions)",
                },
                "path": {
                    "type": "string",
                    "description": "Relative directory or file path to search within (default: '.')",
                },
                "file_pattern": {
                    "type": "string",
                    "description": "Glob pattern to filter filenames (e.g. '*.py', '*.ts', '*.json')",
                },
            },
            "required": ["pattern"],
        },
    ),
    ToolDefinition(
        name="run_command",
        description="Execute a shell command (e.g. pytest, npm test, python -m unittest, flake8, tsc, cargo test) in the project root to build, test, or check code.",
        parameters={
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "The exact shell command line string to run",
                },
                "timeout": {
                    "type": "integer",
                    "description": "Timeout in seconds before terminating the process (default: 60)",
                },
            },
            "required": ["command"],
        },
    ),
    ToolDefinition(
        name="git_diff",
        description="View git diff of modified files in the repository to inspect your changes or verify repository status.",
        parameters={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Optional specific file path to view diff for",
                },
                "staged": {
                    "type": "boolean",
                    "description": "Whether to view staged changes (default: false)",
                },
            },
        },
    ),
    ToolDefinition(
        name="run_tests",
        description=(
            "Run targeted tests, confidence-gated impacted tests (during ACT), or the complete test suite "
            "with automatic framework detection and structured error diagnostics."
        ),
        parameters={
            "type": "object",
            "properties": {
                "targets": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional list of test files or test node names to run specifically (e.g. ['tests/test_auth.py'])",
                },
                "scope": {
                    "type": "string",
                    "enum": ["auto", "impacted", "full"],
                    "description": (
                        "Execution scope: 'auto' uses impacted tests during ACT when confident (with automatic full-suite fallback) "
                        "and enforces the full suite in VALIDATE; 'full' forces the complete test suite."
                    ),
                },
                "timeout": {
                    "type": "integer",
                    "description": "Timeout in seconds (default: 90)",
                },
            },
        },
    ),
    ToolDefinition(
        name="inspect_dependencies",
        description=(
            "Read-only structural analysis tool: inspect resolved module imports, direct/transitive dependents "
            "(blast radius), and confidence-scored impacted test files for one or more workspace files."
        ),
        parameters={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Single relative file path to analyze",
                },
                "paths": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of relative file paths to analyze together",
                },
                "depth": {
                    "type": "integer",
                    "description": "Maximum reverse-dependency traversal depth (1-5, default: 2)",
                },
            },
        },
    ),
    ToolDefinition(
        name="run_linter",
        description=(
            "Auto-detect and run the project's static analysis tool "
            "(ruff, mypy, flake8, eslint, go vet, cargo clippy). "
            "Returns structured errors with file names and line numbers. "
            "Use during validation to catch type errors, style issues, and bugs "
            "that tests may not cover."
        ),
        parameters={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Subdirectory to lint (default: project root)",
                },
                "fix": {
                    "type": "boolean",
                    "description": "Apply auto-fixable suggestions where supported (default: false).",
                },
            },
        },
    ),
    ToolDefinition(
        name="verify_output",
        description=(
            "Run a shell command and assert its output matches expected behavior. "
            "Use this to verify BEHAVIORAL correctness — does the program actually "
            "produce the right output with real inputs? This catches bugs that tests miss."
        ),
        parameters={
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "Shell command to run in the project root",
                },
                "expected_output_contains": {
                    "type": "string",
                    "description": "Substring that MUST appear in stdout+stderr",
                },
                "expected_output_excludes": {
                    "type": "string",
                    "description": "Substring that must NOT appear in stdout+stderr",
                },
                "expected_exit_code": {
                    "type": "integer",
                    "description": "Expected process exit code (default: 0)",
                },
                "timeout": {
                    "type": "integer",
                    "description": "Timeout in seconds (default: 30)",
                },
            },
            "required": ["command"],
        },
    ),
]
