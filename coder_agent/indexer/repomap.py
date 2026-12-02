"""High-signal, dependency-ranked, incrementally cached repository map generator."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING

from coder_agent.indexer.graph import DependencyGraph
from coder_agent.indexer.incremental import IncrementalIndexManager
from coder_agent.indexer.symbols import FileSymbols, extract_symbols_from_file

if TYPE_CHECKING:
    from coder_agent.storage.db import SessionStore

logger = logging.getLogger("coder_agent.indexer.repomap")

_HUB_STEMS = {"types", "models", "schema", "config", "base", "core", "execution_state", "registry"}


def _extract_requirement_terms(requirement: str) -> set[str]:
    """Tokenize natural language requirements into candidate identifiers/module stems."""
    if not requirement:
        return set()
    raw_words = re.findall(r"[A-Za-z_][A-Za-z0-9_./-]*", requirement)
    terms: set[str] = set()
    for w in raw_words:
        terms.add(w.lower())
        for part in re.split(r"[./_-]+", w):
            if part:
                terms.add(part.lower())
        # Split camelCase/PascalCase parts too
        camel_parts = re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z]|$)|\d+", w)
        for cp in camel_parts:
            if len(cp) >= 2:
                terms.add(cp.lower())
    return terms


class RepoMap:
    """Constructs a Personalized-PageRank, token-budgeted structural map of the codebase."""

    def __init__(
        self,
        project_dir: str | Path,
        exclude_patterns: list[str] | None = None,
        max_tokens: int = 1500,
        storage: SessionStore | None = None,
        index_manager: IncrementalIndexManager | None = None,
    ):
        self.project_dir = Path(project_dir).resolve()
        self.exclude_patterns = exclude_patterns or []
        self.max_tokens = max_tokens
        self.storage = storage
        self.index_manager = index_manager or IncrementalIndexManager(
            project_dir=self.project_dir,
            exclude_patterns=self.exclude_patterns,
            storage=self.storage,
            extractor=lambda p, root: extract_symbols_from_file(p, root),
        )
        self.last_graph: DependencyGraph | None = None

    def _collect_source_files(self) -> list[Path]:
        """Collect all relevant source files in the repository."""
        return self.index_manager.collect_source_files()

    def build_graph(self) -> DependencyGraph:
        """Incrementally sync workspace files and return current DependencyGraph."""
        sync_res = self.index_manager.sync()
        graph = DependencyGraph(sync_res.files)
        self.last_graph = graph
        return graph

    def _compute_seed_weights(
        self,
        graph: DependencyGraph,
        requirement: str,
        focus_files: list[str] | None,
    ) -> dict[str, float]:
        seeds: dict[str, float] = {p: 0.1 for p in graph.files}
        focus_norm = {
            f.replace("\\", "/").lstrip("./") for f in (focus_files or []) if f
        }
        req_terms = _extract_requirement_terms(requirement)

        # Symbol lookup index for fast lowercase match
        lower_sym_files: dict[str, set[str]] = {}
        for sym_name, paths in graph.symbol_definitions.items():
            lower_sym_files.setdefault(sym_name.lower(), set()).update(paths)

        for rel_path in graph.files:
            stem = Path(rel_path).stem.lower()
            if stem in _HUB_STEMS:
                seeds[rel_path] += 0.5
            if rel_path in focus_norm:
                seeds[rel_path] += 5.0
            if req_terms:
                if rel_path.lower() in requirement.lower():
                    seeds[rel_path] += 4.0
                elif stem in req_terms and len(stem) >= 3:
                    seeds[rel_path] += 2.5

        for term in req_terms:
            if len(term) < 3:
                continue
            for defining_file in lower_sym_files.get(term, ()):
                seeds[defining_file] = seeds.get(defining_file, 0.1) + 2.0

        return seeds

    def build_map(
        self,
        requirement: str = "",
        focus_files: list[str] | None = None,
    ) -> str:
        """Analyze project sources incrementally and render a compact task-ranked map."""
        graph = self.build_graph()
        if not graph.files:
            return ""

        file_symbols_list: list[FileSymbols] = [
            fs for fs in graph.files.values() if fs.symbols
        ]
        if not file_symbols_list:
            return ""

        seeds = self._compute_seed_weights(graph, requirement, focus_files)
        pr_scores = graph.personalized_pagerank(seed_weights=seeds)
        focus_norm = {
            f.replace("\\", "/").lstrip("./") for f in (focus_files or []) if f
        }

        def _rank_key(fs: FileSymbols) -> tuple[float, int, str]:
            score = pr_scores.get(fs.path, 0.0)
            if fs.path in focus_norm:
                score += 10.0
            return (score, len(graph.dependents.get(fs.path, ())), fs.path)

        ranked_files = sorted(file_symbols_list, key=_rank_key, reverse=True)

        max_chars = max(400, self.max_tokens * 4)
        lines: list[str] = ["## Key Repository Symbols & Architecture:"]
        current_length = len(lines[0]) + 1
        included_files = 0

        for fs in ranked_files:
            dep_in_count = len(graph.dependents.get(fs.path, ()))
            dep_out_count = len(graph.dependencies.get(fs.path, ()))
            meta_parts: list[str] = []
            if dep_in_count:
                meta_parts.append(f"used by {dep_in_count}")
            if dep_out_count:
                meta_parts.append(f"imports {dep_out_count}")
            meta_suffix = f" ({', '.join(meta_parts)})" if meta_parts else ""

            file_header = f"📄 `{fs.path}`{meta_suffix}:"
            symbol_lines: list[str] = []

            for sym in fs.symbols:
                if sym.kind in ("class", "interface", "struct"):
                    doc_hint = f" — {sym.docstring}" if sym.docstring else ""
                    symbol_lines.append(f"  • {sym.kind} **{sym.name}**{doc_hint}")
                elif sym.kind in ("function", "async_function"):
                    doc_hint = f" — {sym.docstring}" if sym.docstring else ""
                    symbol_lines.append(f"  • fn `{sym.name}{sym.signature}`{doc_hint}")
                elif sym.kind in ("method", "async_method"):
                    if not sym.name.split(".")[-1].startswith("_") or sym.name.endswith(".__init__"):
                        symbol_lines.append(f"    - `{sym.name}{sym.signature}`")

            block = "\n".join([file_header] + symbol_lines)
            if current_length + len(block) + 2 > max_chars:
                omitted = len(ranked_files) - included_files
                if omitted > 0:
                    lines.append(f"... [Remaining {omitted} files omitted for brevity] ...")
                break

            lines.append(block)
            current_length += len(block) + 2
            included_files += 1

        return "\n\n".join(lines)
