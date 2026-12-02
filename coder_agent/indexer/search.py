"""Extensible offline-first hybrid code search: AST symbols, identifier-aware BM25, and graph boost."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from coder_agent.indexer.graph import DependencyGraph
from coder_agent.indexer.incremental import IncrementalIndexManager
from coder_agent.indexer.symbols import FileSymbols, Symbol

if TYPE_CHECKING:
    from coder_agent.storage.db import SessionStore


@dataclass
class SearchResult:
    """Represents a matched code location with relevance score."""

    path: str
    line: int
    match_type: str  # "exact_symbol" | "symbol" | "symbol_doc" | "bm25_content" | custom backend tag
    matched_name: str
    snippet: str
    score: float


@dataclass
class FileSearchDocument:
    """Cached searchable representation of a single workspace file."""

    rel_path: str
    lines: list[str]
    tokens: list[str]
    term_counts: Counter[str]
    symbols: list[Symbol] = field(default_factory=list)
    mtime_ns: int = 0
    size_bytes: int = 0


class SearchScorer(Protocol):
    """Pluggable scoring backend interface (allows adding EmbeddingScorer later)."""

    name: str

    def index_documents(
        self,
        docs: dict[str, FileSearchDocument],
        graph: DependencyGraph | None = None,
    ) -> None:
        """Index normalized documents and optional dependency graph."""
        ...

    def score_query(
        self,
        query: str,
        query_tokens: list[str],
    ) -> list[SearchResult]:
        """Return relevance-scored candidate matches for a query."""
        ...


def tokenize_identifier(text: str) -> list[str]:
    """Split camelCase, PascalCase, snake_case, and dotted paths into searchable tokens."""
    if not text:
        return []
    raw_chunks = re.findall(r"[A-Za-z0-9]+", text)
    tokens: list[str] = []
    for chunk in raw_chunks:
        lower_full = chunk.lower()
        sub_parts = re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z]|$)|\d+", chunk)
        if len(sub_parts) > 1:
            tokens.extend(p.lower() for p in sub_parts if p)
        tokens.append(lower_full)
    return tokens


def unique_query_tokens(query: str) -> list[str]:
    """Return order-preserving deduplicated identifier tokens for query evaluation."""
    seen: set[str] = set()
    out: list[str] = []
    for tok in tokenize_identifier(query):
        if len(tok) >= 2 and tok not in seen:
            seen.add(tok)
            out.append(tok)
    return out


class ASTSymbolScorer:
    """Deterministic AST & multi-language symbol scorer."""

    name = "ast_symbol"

    def __init__(self) -> None:
        self._docs: dict[str, FileSearchDocument] = {}

    def index_documents(
        self,
        docs: dict[str, FileSearchDocument],
        graph: DependencyGraph | None = None,
    ) -> None:
        self._docs = docs

    def score_query(self, query: str, query_tokens: list[str]) -> list[SearchResult]:
        results: list[SearchResult] = []
        q_lower = query.strip().lower()
        q_set = set(query_tokens)

        for rel_path, doc in self._docs.items():
            for sym in doc.symbols:
                sym_lower = sym.name.lower()
                short_lower = sym_lower.split(".")[-1]
                sym_tokens = set(tokenize_identifier(sym.name))
                doc_tokens = set(tokenize_identifier(sym.docstring)) if sym.docstring else set()

                score = 0.0
                match_type = ""
                if sym_lower == q_lower or short_lower == q_lower:
                    score = 10.0
                    match_type = "exact_symbol"
                elif q_lower in sym_lower:
                    score = 5.5
                    match_type = "symbol"
                elif q_set and q_set.issubset(sym_tokens):
                    score = 7.5
                    match_type = "symbol"
                elif q_set and len(q_set & sym_tokens) > 0:
                    overlap_ratio = len(q_set & sym_tokens) / max(1, len(q_set))
                    if overlap_ratio >= 0.5:
                        score = 4.5 * overlap_ratio
                        match_type = "symbol"
                elif sym.docstring and (
                    q_lower in sym.docstring.lower()
                    or (q_set and len(q_set & doc_tokens) == len(q_set))
                ):
                    score = 3.0
                    match_type = "symbol_doc"

                if score > 0.0:
                    snippet = f"{sym.kind} {sym.name}{sym.signature}"
                    results.append(
                        SearchResult(
                            path=rel_path,
                            line=sym.line,
                            match_type=match_type,
                            matched_name=sym.name,
                            snippet=snippet,
                            score=score,
                        )
                    )
        return results


class IdentifierBM25Scorer:
    """Offline BM25 lexical retriever operating over identifier-split document tokens."""

    name = "identifier_bm25"

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._docs: dict[str, FileSearchDocument] = {}
        self._df: Counter[str] = Counter()
        self._avg_dl: float = 1.0

    def index_documents(
        self,
        docs: dict[str, FileSearchDocument],
        graph: DependencyGraph | None = None,
    ) -> None:
        self._docs = docs
        self._df = Counter()
        total_len = 0
        for doc in docs.values():
            total_len += len(doc.tokens)
            for term in doc.term_counts:
                self._df[term] += 1
        self._avg_dl = max(1.0, total_len / max(1, len(docs)))

    def score_query(self, query: str, query_tokens: list[str]) -> list[SearchResult]:
        if not self._docs or not query_tokens:
            return []

        n_docs = len(self._docs)
        q_terms = list(query_tokens)
        raw_pattern = re.compile(re.escape(query.strip()), re.IGNORECASE)
        results: list[SearchResult] = []

        for rel_path, doc in self._docs.items():
            dl = max(1, len(doc.tokens))
            bm25 = 0.0
            matched_terms = 0

            # Include path tokens softly so file names like execution_state.py match queries too
            path_tokens = set(tokenize_identifier(rel_path))
            for term in q_terms:
                tf = doc.term_counts.get(term, 0) + (2 if term in path_tokens else 0)
                if tf <= 0:
                    continue
                matched_terms += 1
                df = self._df.get(term, 0)
                idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self._avg_dl))
                bm25 += idf * ((tf * (self.k1 + 1.0)) / max(1e-9, denom))

            if bm25 <= 0.0:
                continue

            # Find representative matching line for pinpoint snippet display
            best_line = 1
            best_snippet = doc.lines[0].strip() if doc.lines else ""
            best_line_hits = -1
            for idx, line in enumerate(doc.lines, start=1):
                if raw_pattern.search(line):
                    best_line = idx
                    best_snippet = line.strip()
                    best_line_hits = len(q_terms) + 1
                    break
                line_toks = set(tokenize_identifier(line))
                hits = len(set(q_terms) & line_toks)
                if hits > best_line_hits:
                    best_line_hits = hits
                    best_line = idx
                    best_snippet = line.strip()

            if len(best_snippet) > 120:
                best_snippet = best_snippet[:117] + "..."

            # Coverage multiplier rewards docs containing all query tokens over partial hits
            coverage = matched_terms / len(q_terms)
            final_score = bm25 * (0.6 + 0.4 * coverage)
            results.append(
                SearchResult(
                    path=rel_path,
                    line=best_line,
                    match_type="bm25_content" if matched_terms == len(q_terms) else "content",
                    matched_name=query.strip(),
                    snippet=best_snippet,
                    score=final_score,
                )
            )

        return results


class HybridCodeSearch:
    """Extensible code search combining AST symbols, identifier BM25, graph boost, and custom scorers."""

    DEFAULT_EXCLUDES = {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        "node_modules",
        ".coder-agent",
        "dist",
        "build",
        ".pytest_cache",
    }

    SUPPORTED_EXTENSIONS = {
        ".py",
        ".js",
        ".jsx",
        ".ts",
        ".tsx",
        ".go",
        ".rs",
        ".json",
        ".md",
        ".toml",
        ".yaml",
        ".yml",
        ".txt",
    }

    def __init__(
        self,
        project_dir: str | Path,
        exclude_dirs: set[str] | None = None,
        storage: SessionStore | None = None,
    ):
        self.project_dir = Path(project_dir).resolve()
        self.exclude_dirs = exclude_dirs or self.DEFAULT_EXCLUDES
        self.storage = storage
        self.index_manager = IncrementalIndexManager(
            project_dir=self.project_dir,
            exclude_patterns=sorted(self.exclude_dirs),
            storage=self.storage,
        )
        self._symbols_cache: dict[str, list[Symbol]] = {}
        self._docs_cache: dict[str, FileSearchDocument] = {}
        self._graph: DependencyGraph | None = None
        self._indexed = False

        self._ast_scorer = ASTSymbolScorer()
        self._bm25_scorer = IdentifierBM25Scorer()
        self._scorers: list[tuple[SearchScorer, float]] = [
            (self._ast_scorer, 1.0),
            (self._bm25_scorer, 1.0),
        ]

    def register_scorer(self, scorer: SearchScorer, weight: float = 1.0) -> None:
        """Attach an additional scoring backend (e.g. a future EmbeddingScorer)."""
        self._scorers.append((scorer, float(weight)))
        if self._indexed:
            scorer.index_documents(self._docs_cache, self._graph)

    def index(self) -> None:
        """Synchronize source symbols and searchable documents incrementally."""
        sync_res = self.index_manager.sync()
        file_symbols_map: dict[str, FileSymbols] = sync_res.files
        self._symbols_cache = {
            rel: fs.symbols for rel, fs in file_symbols_map.items() if fs.symbols
        }
        self._graph = DependencyGraph(file_symbols_map)

        seen_paths: set[str] = set()
        for fpath in self._walk_files():
            try:
                rel_path = fpath.relative_to(self.project_dir).as_posix()
                st = fpath.stat()
                mtime_ns = int(st.st_mtime_ns)
                size_bytes = int(st.st_size)
            except Exception:
                continue

            seen_paths.add(rel_path)
            existing = self._docs_cache.get(rel_path)
            if (
                existing is not None
                and existing.mtime_ns == mtime_ns
                and existing.size_bytes == size_bytes
            ):
                # Keep AST symbols synchronized cleanly even on document hit
                existing.symbols = self._symbols_cache.get(rel_path, [])
                continue

            try:
                text = fpath.read_text(encoding="utf-8", errors="replace")
            except Exception:
                continue
            lines = text.splitlines()
            tokens = tokenize_identifier(text)
            self._docs_cache[rel_path] = FileSearchDocument(
                rel_path=rel_path,
                lines=lines,
                tokens=tokens,
                term_counts=Counter(tokens),
                symbols=self._symbols_cache.get(rel_path, []),
                mtime_ns=mtime_ns,
                size_bytes=size_bytes,
            )

        for stale in [p for p in self._docs_cache if p not in seen_paths]:
            self._docs_cache.pop(stale, None)

        for scorer, _ in self._scorers:
            scorer.index_documents(self._docs_cache, self._graph)

        self._indexed = True

    def refresh_file(self, rel_path: str) -> None:
        """Incrementally update search structures after an edit/write."""
        self.index_manager.refresh_path(rel_path)
        self._indexed = False

    def remove_file(self, rel_path: str) -> None:
        """Remove a deleted file from search structures cleanly."""
        self.index_manager.remove_path(rel_path)
        norm = rel_path.replace("\\", "/").lstrip("./")
        self._docs_cache.pop(norm, None)
        self._symbols_cache.pop(norm, None)
        self._indexed = False

    def _walk_files(self) -> list[Path]:
        """Collect source files excluding ignored directories."""
        if not self.project_dir.exists():
            return []
        matched: list[Path] = []
        for p in sorted(self.project_dir.rglob("*")):
            if any(part in self.exclude_dirs for part in p.parts):
                continue
            if p.is_file() and p.suffix.lower() in self.SUPPORTED_EXTENSIONS:
                matched.append(p)
        return matched

    def _graph_centrality_multiplier(self, rel_path: str) -> float:
        if not self._graph:
            return 1.0
        dep_in = len(self._graph.dependents.get(rel_path, ()))
        return 1.0 + 0.15 * min(dep_in, 10)

    def search(
        self,
        query: str,
        max_results: int = 15,
        *,
        mode: str = "hybrid",
    ) -> list[SearchResult]:
        """Search workspace using registered scorers + dependency graph centrality boost."""
        if not self._indexed:
            self.index()

        query = query.strip()
        if not query:
            return []

        q_tokens = unique_query_tokens(query)
        mode_lower = (mode or "hybrid").lower()
        merged: dict[tuple[str, int], SearchResult] = {}

        for scorer, weight in self._scorers:
            if mode_lower == "symbol" and scorer.name != "ast_symbol":
                continue
            for res in scorer.score_query(query, q_tokens):
                boosted = res.score * weight * self._graph_centrality_multiplier(res.path)
                key = (res.path, res.line)
                prev = merged.get(key)
                if prev is None:
                    merged[key] = SearchResult(
                        path=res.path,
                        line=res.line,
                        match_type=res.match_type,
                        matched_name=res.matched_name,
                        snippet=res.snippet,
                        score=round(boosted, 4),
                    )
                else:
                    # Additive signal fusion while keeping best diagnostic snippet
                    best_type = prev.match_type
                    best_name = prev.matched_name
                    best_snippet = prev.snippet
                    if res.match_type in ("exact_symbol", "symbol") and prev.match_type not in (
                        "exact_symbol",
                        "symbol",
                    ):
                        best_type = res.match_type
                        best_name = res.matched_name
                        best_snippet = res.snippet
                    merged[key] = SearchResult(
                        path=res.path,
                        line=res.line,
                        match_type=best_type,
                        matched_name=best_name,
                        snippet=best_snippet,
                        score=round(prev.score + boosted * 0.5, 4),
                    )

        ranked = sorted(merged.values(), key=lambda r: (-r.score, r.path, r.line))
        return ranked[:max_results]
