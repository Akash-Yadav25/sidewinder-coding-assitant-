"""Task-aware project context analyzer, RepoMap orchestrator, and memory/skill aggregator."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

from coder_agent.indexer.repomap import RepoMap
from coder_agent.providers.registry import DEFAULT_REGISTRY
from coder_agent.skills import SkillLoader
from coder_agent.tools.list_directory import _is_excluded

if TYPE_CHECKING:
    from coder_agent.config import Config
    from coder_agent.storage.db import SessionStore


class ContextBuilder:
    """Builds a task-prioritized project overview for the LLM system prompt."""

    def __init__(self, config: Config):
        self.config = config

    def detect_project_type(self, root: Path) -> list[str]:
        """Detect project technologies from marker files."""
        types = []
        if (root / "pyproject.toml").is_file() or (root / "requirements.txt").is_file() or (root / "setup.py").is_file():
            types.append("Python")
        if (root / "package.json").is_file():
            types.append("Node.js / JavaScript / TypeScript")
        if (root / "Cargo.toml").is_file():
            types.append("Rust")
        if (root / "go.mod").is_file():
            types.append("Go")
        if (root / "pom.xml").is_file() or (root / "build.gradle").is_file():
            types.append("Java")
        if (root / "CMakeLists.txt").is_file() or (root / "Makefile").is_file():
            types.append("C/C++ or Make")
        return types or ["General Codebase"]

    def build_tree(self, root: Path, max_depth: int = 3, max_entries: int | None = None) -> str:
        """Render a clean, depth- and entry-limited ASCII tree."""
        lines: list[str] = [f"{root.name}/"]
        emitted = 0
        truncated = False

        def _traverse(curr: Path, prefix: str, depth: int) -> None:
            nonlocal emitted, truncated
            if depth > max_depth or truncated:
                return

            try:
                entries = sorted(list(curr.iterdir()), key=lambda p: (not p.is_dir(), p.name.lower()))
            except PermissionError:
                return

            valid = [
                e
                for e in entries
                if not _is_excluded(e, root, self.config.exclude_patterns)
            ]

            for idx, entry in enumerate(valid):
                if max_entries is not None and emitted >= max_entries:
                    truncated = True
                    lines.append(f"{prefix}└── ... [tree capped at max_context_files={max_entries}]")
                    return

                is_last = idx == len(valid) - 1
                connector = "└── " if is_last else "├── "
                sub_prefix = "    " if is_last else "│   "

                emitted += 1
                if entry.is_dir():
                    lines.append(f"{prefix}{connector}{entry.name}/")
                    _traverse(entry, prefix + sub_prefix, depth + 1)
                else:
                    lines.append(f"{prefix}{connector}{entry.name}")

        _traverse(root, "", 1)
        return "\n".join(lines)

    def extract_key_configs(self, root: Path) -> str:
        """Extract summaries of essential configuration files."""
        summaries: list[str] = []

        pkg_json = root / "package.json"
        if pkg_json.is_file():
            try:
                data = json.loads(pkg_json.read_text(encoding="utf-8"))
                scripts = data.get("scripts", {})
                deps = list(data.get("dependencies", {}).keys())[:10]
                dev_deps = list(data.get("devDependencies", {}).keys())[:10]
                summary = f"**package.json** (name: {data.get('name', 'unnamed')})\n"
                if scripts:
                    summary += f"- Scripts: {', '.join(f'{k}: `{v}`' for k, v in scripts.items())}\n"
                if deps:
                    summary += f"- Dependencies: {', '.join(deps)}\n"
                if dev_deps:
                    summary += f"- DevDependencies: {', '.join(dev_deps)}\n"
                summaries.append(summary)
            except Exception:
                pass

        pyproject = root / "pyproject.toml"
        if pyproject.is_file():
            try:
                content = pyproject.read_text(encoding="utf-8")
                truncated = "\n".join(content.splitlines()[:30])
                summaries.append(f"**pyproject.toml (first 30 lines):**\n```toml\n{truncated}\n```")
            except Exception:
                pass

        test_hints = []
        if (root / "pytest.ini").is_file() or (root / "tests").is_dir() or any(root.glob("test_*.py")):
            test_hints.append("Python tests detected: use `pytest` or `python -m unittest` to run tests.")
        if pkg_json.is_file():
            test_hints.append("Node.js tests detected: check scripts in package.json (e.g. `npm test`).")
        if (root / "Cargo.toml").is_file():
            test_hints.append("Rust detected: use `cargo test` to execute test suites.")

        if test_hints:
            summaries.append("**Testing Guidance:**\n" + "\n".join(f"- {h}" for h in test_hints))

        return "\n\n".join(summaries)

    def _compute_repomap_budget(self, context_budget_tokens: int | None) -> int:
        if context_budget_tokens is not None:
            return max(600, min(3500, int(context_budget_tokens)))
        cap = DEFAULT_REGISTRY.get_model(
            getattr(self.config, "provider", "bedrock"),
            getattr(self.config, "model", ""),
        )
        if cap.context_window <= 16_384:
            return 800
        if cap.context_window >= 128_000:
            return 2400
        return 1500

    @staticmethod
    def _dirty_git_files(root: Path) -> list[str]:
        """Collect uncommitted workspace files as soft focus hints."""
        if not (root / ".git").exists():
            return []
        try:
            proc = subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=str(root),
                capture_output=True,
                text=True,
                timeout=3,
            )
            if proc.returncode != 0:
                return []
            files: list[str] = []
            for line in proc.stdout.splitlines():
                if len(line) > 3:
                    candidate = line[3:].strip().split(" -> ")[-1].strip()
                    if candidate:
                        files.append(candidate)
            return files[:20]
        except Exception:
            return []

    def build(
        self,
        project_dir: str,
        requirement: str = "",
        focus_files: list[str] | None = None,
        context_budget_tokens: int | None = None,
        storage: SessionStore | None = None,
    ) -> str:
        """Generate the task-prioritized project context string."""
        root = Path(project_dir).resolve()
        project_types = self.detect_project_type(root)
        max_ctx_files = max(20, int(getattr(self.config, "max_context_files", 50) or 50))
        tree = self.build_tree(root, max_depth=3, max_entries=max_ctx_files * 3)
        configs = self.extract_key_configs(root)

        parts = [
            f"## Project Root: `{root.name}`",
            f"## Project Type: {', '.join(project_types)}",
            "## Directory Structure:",
            f"```text\n{tree}\n```",
        ]
        if configs:
            parts.append("## Project Configurations & Testing Instructions:")
            parts.append(configs)

        # Workspace rules (SIDEWINDER.md / .coder-agent/rules) and lazy skills
        try:
            skill_ctx = SkillLoader(root).render_context(requirement=requirement)
            if skill_ctx:
                parts.append(skill_ctx)
        except Exception:
            pass

        # Persisted project memory (only read when storage passed or already present)
        active_storage = storage
        if active_storage is None and (root / ".coder-agent" / "sessions.db").is_file():
            try:
                from coder_agent.storage.db import SessionStore

                active_storage = SessionStore(root)
            except Exception:
                active_storage = None

        if active_storage is not None and hasattr(active_storage, "get_all_memory"):
            try:
                mem = active_storage.get_all_memory()
                if mem:
                    mem_lines = ["## Project Memory (Verified Conventions):"]
                    for k, v in list(mem.items())[:10]:
                        mem_lines.append(f"- `{k}`: {v}")
                    parts.append("\n".join(mem_lines))
            except Exception:
                pass

        # Task-seeded Personalized PageRank RepoMap with incremental caching
        try:
            effective_focus = list(focus_files or [])
            for dirty in self._dirty_git_files(root):
                if dirty not in effective_focus:
                    effective_focus.append(dirty)
            map_budget = self._compute_repomap_budget(context_budget_tokens)
            repo_map = RepoMap(
                root,
                self.config.exclude_patterns,
                max_tokens=map_budget,
                storage=active_storage,
            ).build_map(requirement=requirement, focus_files=effective_focus or None)
            if repo_map:
                parts.append(repo_map)
        except Exception:
            pass

        return "\n\n".join(parts)
