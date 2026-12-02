# Sidewinder Coding Assistant (`coder-agent`) v2.1

> A production-grade, highly resilient **AI Coding Assistant CLI** comparable to Anthropic's Claude Code and OpenAI's Codex CLI. It features a structured **Plan → Act → Validate (PAV)** reasoning loop, multi-line interactive input, behavioral validation, static analysis, hybrid symbol search, Git checkpoints, and self-healing error recovery.

---

## Key Capabilities

- **Plan → Act → Validate (PAV) Reasoning Loop**: Automatically switches on for complex tasks or architectural refactorings. Explicitly analyzes root cause and designs a structured `<plan>` before making changes, acts to implement, validates against both unit tests and actual program behavior, and enters a **Diagnose → Replan** cycle if checks fail.
- **Dedicated Execution-State Manager (`execution_state.py`)**: Formal finite state machine governing global iterations, pause-aware wall-clock timeouts (`--max-time`), cumulative token & USD budgets (`--max-token-budget`, `--max-cost`), mutation-aware repeated tool-call loop detection, phase-gated tool policies, cooperative pause/resume (`Ctrl+C` → `PAUSED`, `/resume`, `--resume`), and crash/exception recovery with atomic SQLite transition auditing (`execution_runs`, `execution_transitions`).
- **Antigravity-Style Interactive Text Box**: A modern, framed Unicode text box (`╭─`, `│`, `╰─`) with bracketed paste mode powered by `prompt_toolkit`. Paste full multi-line code blocks directly into the box without terminal clutter or premature execution on empty lines. Single Enter submits immediately; `Shift+Enter` inserts line breaks. Features floating autocomplete menus for all slash commands.
- **Behavioral Verification Tool (`verify_output`)**: Solves the "tests pass but code is still wrong" pitfall by running commands and asserting expected stdout/stderr output and exit codes against real-world inputs.
- **Automated Static Analysis Tool (`run_linter`)**: Auto-detects and executes the project's static analysis tool (`ruff`, `mypy`, `flake8`, `eslint`, `go vet`, `cargo clippy`) to catch type mismatches, syntax issues, and bugs before concluding.
- **Context Output Truncation & Dynamic Compaction**: Overly large tool outputs are truncated safely, while conversation compaction scales dynamically against the active model's registered context window (`providers/registry.py`).
- **Model Capability Registry & Env-Aware Provider Readiness**: Unified metadata (`context_window`, `max_output_tokens`, pricing, capabilities) with **AWS Bedrock** preserved as default, explicit missing-credential reporting upfront, and credential-filtered `/model` suggestions and autocomplete.
- **Resilient Multi-Provider Orchestration**: Seamlessly swap between **AWS Bedrock (Converse API, default)**, **Anthropic Claude**, **Azure OpenAI**, and **Local LLMs (Ollama / LM Studio / vLLM)**. Built-in exponential backoff with full jitter recovers from HTTP 429 rate limits, 500/503 errors, and temporary network interruptions.
- **Precise Search-and-Replace Hunk Editing (`edit_file`)**: Eliminates destructive full-file overwrites. Targets exact code chunks with trailing-whitespace tolerance and line-numbered disambiguation, saving thousands of tokens and preserving existing formatting.
- **Git Checkpoint & Instant Rollback (`/undo`)**: Automatically creates workspace git checkpoints before tool side-effects take place. Revert any buggy modifications or unwanted changes with a single `/undo` command.
- **Incremental Repository Intelligence & Extensible Search**:
  - **Incremental SQLite File Index (`file_index`)**: Skips untouched files across turns and sessions using `mtime_ns`, size, and SHA-256 verification.
  - **Code Dependency Graph & Task-Seeded Personalized PageRank (`indexer/graph.py`)**: Resolves cross-file imports across Python/JS/TS/Go/Rust, prioritizes `RepoMap` for the current requirement, and powers read-only `inspect_dependencies` blast-radius inspection.
  - **Extensible Hybrid Code Search (`indexer/search.py`)**: Combines AST symbol matching, identifier-aware BM25 (`camelCase`/`snake_case` splitting), and dependency graph centrality via a pluggable `SearchScorer` pipeline (ready for future dense embedding scorers).
- **Prompts, Lazy Workspace Skills & Project Memory**: Extracts phase-filtered system prompts (`prompts.py`) showing only permitted tools per PAV phase, lazily loads `SIDEWINDER.md`/`.coder-agent/rules/*.md`/`.coder-agent/skills/*/SKILL.md` (`skills.py`), and persists verified test/lint conventions in SQLite `project_memory`.
- **Context Compaction & Sliding Window**: Automatically compacts older conversation turns when approaching model context capacity, ensuring long-running sessions never overflow LLM token limits.
- **Persistent SQLite Session Store**: Saves all session turns, tool calls, execution runs, incremental file index, and checkpoints to SQLite (`.coder-agent/sessions.db`). Continue any past session with `--resume`.
- **Confidence-Gated Impacted Test Runner (`run_tests`)**: Selects impacted test files automatically during `ACT` for fast inner-loop feedback (with automatic full-suite fallback when uncertain) while enforcing the complete test suite during PAV `VALIDATE`.
- **Guarded Security Boundary**:
  - **Symlink Traversal Shield**: Resolves canonical paths (`os.path.realpath`) to prevent jailbreak attacks outside workspace roots.
  - **Secret Detection & Redaction**: Scans prompts and tool outputs for AWS keys, GitHub tokens, OpenAI/Anthropic API keys, and private keys, redacting them to `[REDACTED_*]` before external transmission.
  - **Command Blocklist & Approvals**: Blocks dangerous shell patterns (`rm -rf /`, `mkfs`, fork bombs) and requests interactive `[y/N]` confirmation in destructive mode.
- **Real-Time Token & Cost Analytics**: Real-time token monitoring and pricing calculator for input/output tokens per provider. Inspect with `/cost` or at turn completion.
- **Model Context Protocol (MCP) Integration**: Connect external tools via `.coder-agent/mcp.json` over stdio JSON-RPC transport.
- **Autonomous Self-Review Pass**: Automatically verifies AST syntax on modified Python files, triggering a self-correction turn in the agent loop if syntax errors or regressions are detected.
- **Advanced Interactive REPL**: Multi-turn conversational continuity with graceful signal handling (`Ctrl+C` cancels current streaming/command without killing the CLI) and full slash command routing.

---

## Architecture

```mermaid
flowchart TD
    subgraph UI_Layer ["CLI and Interactive Experience"]
        CLI["CLI Entry (coder-agent)"]
        REPL["Persistent REPL (interactive.py)"]
        Signals["Signal Handler (SIGINT Trap)"]
        SlashCmd["Slash Commands (commands.py)"]
    end

    subgraph Core_Engine ["Orchestration and Intelligence Core"]
        AgentCore["Agent Loop (agent.py)"]
        StateMgr["Execution-State Manager (execution_state.py)"]
        PromptsSkills["Dynamic Prompts & Lazy Skills (prompts.py / skills.py)"]
        CtxBuilder["Task-Aware ContextBuilder (context.py)"]
        Compactor["Context Compactor and Budgeter (compactor.py)"]
        RepoIntel["Incremental Index, Dep Graph & Impact (indexer/)"]
        HybridSearch["Extensible SearchScorer Pipeline (indexer/search.py)"]
    end

    subgraph Memory_Safety ["Persistence and Boundary Guard"]
        SQLiteStore["SQLite Store: Sessions, Runs, Index & Memory (storage/db.py)"]
        StoreModels["Storage Record Models (storage/models.py)"]
        GitMgr["Git Checkpoint and Rollback Engine (git.py)"]
        SafetyShield["Safety and Symlink Shield (safety.py)"]
        SecretMasker["Secret Scanner and Redactor (safety_secrets.py)"]
    end

    subgraph Tools_Subsystem ["Workspace Tools and MCP"]
        ToolReg["Tool Registry (Dynamic and Parallel)"]
        EditTool["edit_file (Search and Replace)"]
        TestTool["run_tests (Impact-Selected ACT / Full VALIDATE)"]
        DepTool["inspect_dependencies (Blast Radius & Impact)"]
        GitTool["git_diff (Self-Inspection)"]
        MCPClient["MCP Client over stdio (mcp/)"]
        AtomicTools["read_file / write_file / delete_file / run_command / search_code"]
    end

    subgraph Providers_Subsystem ["Resilient Multi-Provider LLMs"]
        ModelReg["Model Capability & Credential Registry (providers/registry.py)"]
        Resilience["Exponential Backoff and Jitter (resilience.py)"]
        Cost["Token and Cost Calculator (cost.py)"]
        Backends["Bedrock (Default) | Anthropic | Azure OpenAI | Ollama"]
    end

    CLI --> REPL
    REPL --> Signals
    REPL --> SlashCmd
    REPL --> AgentCore

    CLI --> ModelReg
    SlashCmd --> ModelReg
    AgentCore --> ModelReg
    AgentCore --> StateMgr
    AgentCore --> PromptsSkills
    AgentCore --> CtxBuilder
    AgentCore --> Compactor
    AgentCore --> SafetyShield
    AgentCore --> Tools_Subsystem
    CtxBuilder --> RepoIntel
    RepoIntel --> HybridSearch
    AgentCore --> RepoIntel
    AgentCore --> SQLiteStore
    StateMgr --> SQLiteStore
    StateMgr -. "phase tool policy" .-> Tools_Subsystem
    SQLiteStore --> StoreModels
    AgentCore --> GitMgr

    Tools_Subsystem --> SafetyShield
    SafetyShield --> SecretMasker
    SecretMasker --> Providers_Subsystem
    ModelReg --> Cost
    Providers_Subsystem --> Resilience
    Resilience --> Backends
```

---

## Installation

### Prerequisites
- Python 3.11+
- Virtual environment (recommended)
- Git (recommended for checkpoints)

### Setup
```bash
# Clone the repository
git clone https://github.com/Akash-Yadav25/sidewinder-coding-assitant-.git
cd sidewinder-coding-assitant-

# Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install in editable mode with development dependencies
pip install -e ".[dev]"
```

Verify installation:
```bash
coder-agent --version
# Output: coder-agent 2.1.0
```

---

## Configuration

Configuration can be set via environment variables, CLI options, or a `.coder-agent.json` file in your workspace root.

```bash
cp .env.example .env
```

### 1. AWS Bedrock (Converse API, Default)
```bash
export CODER_AGENT_PROVIDER=bedrock
export AWS_REGION=us-east-1
export AWS_ACCESS_KEY_ID=AKIA...
export AWS_SECRET_ACCESS_KEY=...
export CODER_AGENT_MODEL=anthropic.claude-sonnet-4-20250514-v1:0
```

### 2. Anthropic (Direct API)
```bash
export CODER_AGENT_PROVIDER=anthropic
export ANTHROPIC_API_KEY=sk-ant-api03-...
export CODER_AGENT_MODEL=claude-sonnet-4-20250514
```

### 3. Azure OpenAI
```bash
export CODER_AGENT_PROVIDER=azure
export AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com
export AZURE_OPENAI_API_KEY=your-api-key
export AZURE_OPENAI_API_VERSION=2024-10-01-preview
export CODER_AGENT_MODEL=gpt-4o
```

### 4. Ollama / Local LLM (OpenAI-Compatible)
Ensure Ollama is running locally with a tool-calling model:
```bash
ollama run llama3.2
export CODER_AGENT_PROVIDER=ollama
export OLLAMA_BASE_URL=http://localhost:11434/v1
export CODER_AGENT_MODEL=llama3.2
```

---

## Usage

### Direct Task Execution
Execute a requirement directly and let the agent inspect the codebase, implement changes, verify with tests, and display unified diffs:

```bash
coder-agent "Fix the division by zero edge case in calculator.py and ensure tests pass"
```

Target a specific repository directory:
```bash
coder-agent --project-dir ./examples/sample_project "Run pytest and fix all failing tests"
```

Select a specific provider and model:
```bash
coder-agent -p bedrock -m anthropic.claude-3-5-sonnet-20241022-v2:0 "Add type hints to auth/router.py"
```

### Interactive REPL Mode
Launch an ongoing conversational coding session:

```bash
coder-agent -i
```

Resume a prior session:
```bash
# Resume latest session
coder-agent -i --resume

# Resume specific session by ID or paused run ID
coder-agent -i --resume sess_1731456000
coder-agent --resume run_1731456100_a1b2c3d4
```

Run with execution guardrails & strict verification:
```bash
coder-agent --max-time 300 --max-token-budget 80000 --max-cost 1.50 --completion-policy strict "Refactor auth module"
```

### Slash Commands Reference

| Slash Command | Description |
| :--- | :--- |
| `/diff` | Display colorized git diff of all changes made during the session |
| `/undo` | Rollback workspace to the pre-task git checkpoint |
| `/commit [msg]` | Safely stage and commit changes to Git (excluding internal `.coder-agent/`) |
| `/compact` | Compact message history into synthesized milestones |
| `/cost` | Display cumulative token metrics and estimated USD cost |
| `/model [name]` | Inspect active provider readiness, credential-filtered models, or switch provider/model |
| `/context` | Inspect model context budget, discovered skills, and persisted project memory |
| `/index [rebuild]` | Display or force-rebuild incremental file index, dependency graph, and discovered tests |
| `/phase` | Display last task phase progression (`PLAN` → `ACT` → `VALIDATE` → `DIAGNOSE`) |
| `/plan` | Display last structured `<plan>` generated by the agent |
| `/reasoning [mode]` | Display or set reasoning mode (`auto`, `always`, `never`) |
| `/runs` | List recent execution runs with status, phase, step count, tokens, and cost |
| `/resume [run_id]` | Resume a `PAUSED` or crash-recovered execution run from SQLite |
| `/history` | Display the last 10 conversation turns in a structured table |
| `/reset` | Clear active conversation history while keeping the session alive |
| `/config` | Print active CLI, model, and reasoning loop configuration |
| `/clear` | Clear the terminal screen |
| `/help` | Display guidance on all slash commands |
| `/exit` or `/quit` | Terminate the interactive session |

---

## Safety & Security Policies

Configure safety behavior with `--approval`:

| Approval Mode | Overwriting Files (`write_file`, `edit_file`) | Deleting Files | Shell & Test Commands | Creating New Files |
| :--- | :--- | :--- | :--- | :--- |
| `destructive` *(default)* | Prompts with unified diff `[y/N]` | Prompts `[y/N]` | Prompts `[y/N]` | Auto-approved |
| `always` | Prompts `[y/N]` | Prompts `[y/N]` | Prompts `[y/N]` | Prompts `[y/N]` |
| `never` *(CI/Tests)* | Auto-approved | Auto-approved | Auto-approved | Auto-approved |

- **Symlink Traversal Guard**: Canonical paths are resolved before every file read or write. Access outside the workspace root is rejected with a `Security violation`.
- **Secret Scanner**: High-entropy API keys, AWS credentials, and private keys are redacted to `[REDACTED_*]` before being sent to LLMs.
- **Command Blocklist**: Automatically rejects dangerous patterns (`rm -rf /`, `sudo`, `mkfs`, fork bombs, etc.).

---

## Tools Reference

The agent utilizes standard, provider-agnostic tools (12 total):
1. `edit_file`: Precise search-and-replace hunk editing with fuzzy matching and collision rejection.
2. `read_file`: Reads files with optional line-number ranges.
3. `write_file`: Creates new files or overwrites existing files with diff previews.
4. `delete_file`: Deletes files with confirmation.
5. `list_directory`: Recursively inspects file trees, respecting `.gitignore` and default exclusions.
6. `search_code`: Searches files via regex (default), extensible AST+BM25+graph hybrid retrieval (`mode="hybrid"`), or symbol lookup (`mode="symbol"`).
7. `inspect_dependencies`: Read-only analysis of resolved imports, transitive blast radius, and impacted tests.
8. `run_tests`: Confidence-gated impacted test execution during `ACT` (with full-suite fallback) and enforced complete test suite during `VALIDATE`.
9. `run_command`: Executes general shell commands within the project root.
10. `git_diff`: Allows the agent to self-inspect unstaged modifications.
11. `run_linter`: Auto-detects and runs static analysis (ruff, mypy, flake8, eslint, go vet, cargo clippy).
12. `verify_output`: Runs commands and asserts actual stdout/stderr against expectations to ensure behavioral correctness.

---

## Evaluation Benchmark (`evals/`)

Sidewinder Coding Assistant includes an automated evaluation harness inspired by SWE-bench for benchmarking task completion, token efficiency, and recovery:

```bash
# Run evaluation test suite
pytest tests/test_evals.py tests/test_benchmark_tasks.py -v
```

Tasks are defined in `evals/tasks/benchmark_tasks.py`:
- `bugfix_zerodiv`: ZeroDivisionError diagnosis and fix.
- `feature_power`: Adding exponentiation with negative and zero exponents.
- `refactor_type_hints`: Adding complete type hints and docstrings verified via AST.

---

## Automated Test Suite

Run all 201 unit and integration tests:

```bash
pytest tests/ -v
```

```text
============================= 201 passed in 4.64s ==============================
```

---

## License

MIT License. See [LICENSE](LICENSE) for details.
