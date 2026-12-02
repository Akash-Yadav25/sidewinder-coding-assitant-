"""Code dependency graph, Personalized PageRank, and blast-radius analysis."""

from __future__ import annotations

from collections import defaultdict, deque
from pathlib import Path, PurePosixPath
from typing import Any

from coder_agent.indexer.symbols import FileSymbols


class DependencyGraph:
    """File-level directed dependency & symbol-reference graph over indexed source files."""

    def __init__(self, indexed_files: dict[str, FileSymbols]):
        self.files: dict[str, FileSymbols] = dict(indexed_files)
        self.dependencies: dict[str, set[str]] = {p: set() for p in self.files}
        self.dependents: dict[str, set[str]] = {p: set() for p in self.files}
        self.symbol_definitions: dict[str, set[str]] = defaultdict(set)
        self.symbol_references: dict[str, set[str]] = {}
        self._known_paths: set[str] = set(self.files.keys())
        self._module_index: dict[str, str] = {}

        self._build_module_index()
        self._build_edges_and_symbols()

    def _build_module_index(self) -> None:
        for rel_path in self._known_paths:
            pure = PurePosixPath(rel_path)
            if pure.suffix == ".py":
                parts = list(pure.with_suffix("").parts)
                if parts and parts[-1] == "__init__":
                    parts = parts[:-1]
                if parts:
                    dotted = ".".join(parts)
                    self._module_index[dotted] = rel_path
                    if len(parts) > 1 and parts[0] == "src":
                        self._module_index[".".join(parts[1:])] = rel_path
            elif pure.suffix in (".ts", ".tsx", ".js", ".jsx"):
                no_ext = pure.with_suffix("").as_posix()
                self._module_index[no_ext] = rel_path

    def _resolve_python_import(
        self, source_path: str, level: int, module: str, names: list[str]
    ) -> set[str]:
        resolved: set[str] = set()
        if level > 0:
            src_dir = PurePosixPath(source_path).parent
            anchor = src_dir
            for _ in range(level - 1):
                if anchor == PurePosixPath("."):
                    break
                anchor = anchor.parent

            base_parts = [] if anchor == PurePosixPath(".") else list(anchor.parts)
            mod_parts = [p for p in module.split(".") if p] if module else []
            prefix = ".".join(base_parts + mod_parts)
            if prefix and prefix in self._module_index:
                resolved.add(self._module_index[prefix])
            for name in names:
                cand = f"{prefix}.{name}" if prefix else name
                if cand in self._module_index:
                    resolved.add(self._module_index[cand])
            return resolved

        if module:
            if module in self._module_index:
                resolved.add(self._module_index[module])
            for name in names:
                sub = f"{module}.{name}"
                if sub in self._module_index:
                    resolved.add(self._module_index[sub])
        return resolved

    def _resolve_js_import(self, source_path: str, target: str) -> set[str]:
        if not target.startswith("."):
            return set()
        base = PurePosixPath(source_path).parent
        combined = (base / target).as_posix()
        # Normalize '..' segments deterministically in POSIX form
        norm_parts: list[str] = []
        for part in combined.split("/"):
            if part in ("", "."):
                continue
            if part == "..":
                if norm_parts:
                    norm_parts.pop()
            else:
                norm_parts.append(part)
        joined = "/".join(norm_parts)

        candidates = [joined] + [
            f"{joined}{ext}" for ext in (".ts", ".tsx", ".js", ".jsx")
        ] + [
            f"{joined}/index{ext}" for ext in (".ts", ".tsx", ".js", ".jsx")
        ]
        for cand in candidates:
            if cand in self._known_paths:
                return {cand}
        return set()

    def _resolve_generic_import(self, source_path: str, fs: FileSymbols) -> set[str]:
        resolved: set[str] = set()
        if fs.language == "python":
            rel_entries = fs.relative_imports or [(0, imp, []) for imp in fs.imports]
            for level, mod, names in rel_entries:
                resolved.update(self._resolve_python_import(source_path, level, mod, names))
        elif fs.language in ("javascript", "typescript"):
            for imp in fs.imports:
                resolved.update(self._resolve_js_import(source_path, imp))
        else:
            for imp in fs.imports:
                stem = imp.replace("::", "/").split("/")[-1]
                for cand in self._known_paths:
                    if Path(cand).stem == stem and cand != source_path:
                        resolved.add(cand)
        resolved.discard(source_path)
        return resolved

    def _build_edges_and_symbols(self) -> None:
        for rel_path, fs in self.files.items():
            targets = self._resolve_generic_import(rel_path, fs)
            for tgt in targets:
                self.dependencies[rel_path].add(tgt)
                self.dependents[tgt].add(rel_path)

            for sym in fs.symbols:
                short_name = sym.name.split(".")[-1]
                self.symbol_definitions[sym.name].add(rel_path)
                self.symbol_definitions[short_name].add(rel_path)

            self.symbol_references[rel_path] = set(fs.references)

    def personalized_pagerank(
        self,
        seed_weights: dict[str, float] | None = None,
        damping: float = 0.85,
        iterations: int = 20,
    ) -> dict[str, float]:
        """Compute iterative Personalized PageRank emphasizing depended-on hubs & seed tasks.

        Importance flows primarily along ``importer -> imported`` (high out-vote weight 1.0)
        and mildly along ``imported -> importer`` (weight 0.25) so tightly coupled callers
        of seed modules also stay prioritized when relevant.
        """
        nodes = sorted(self._known_paths)
        if not nodes:
            return {}

        n = len(nodes)
        personalization: dict[str, float] = {}
        if seed_weights:
            for node in nodes:
                personalization[node] = max(0.0, float(seed_weights.get(node, 0.0)))
        total_seed = sum(personalization.values())
        if total_seed <= 0.0:
            personalization = {node: 1.0 / n for node in nodes}
        else:
            personalization = {node: w / total_seed for node, w in personalization.items()}

        # Build weighted neighbor transitions out of each node
        weighted_out: dict[str, list[tuple[str, float]]] = {}
        for node in nodes:
            neighbors: list[tuple[str, float]] = []
            for dep in self.dependencies.get(node, ()):
                neighbors.append((dep, 1.0))
            for rev in self.dependents.get(node, ()):
                neighbors.append((rev, 0.25))
            total_w = sum(w for _, w in neighbors)
            if total_w > 0:
                weighted_out[node] = [(nbr, w / total_w) for nbr, w in neighbors]
            else:
                weighted_out[node] = []

        ranks = dict(personalization)
        for _ in range(iterations):
            new_ranks = {node: (1.0 - damping) * personalization[node] for node in nodes}
            dangling_mass = 0.0
            for node in nodes:
                outs = weighted_out[node]
                r = ranks[node]
                if not outs:
                    dangling_mass += r
                    continue
                for nbr, prob in outs:
                    new_ranks[nbr] += damping * r * prob
            if dangling_mass > 0.0:
                for node in nodes:
                    new_ranks[node] += damping * dangling_mass * personalization[node]
            ranks = new_ranks

        return ranks

    def blast_radius(self, file_paths: str | list[str], max_hops: int = 2) -> dict[str, Any]:
        """Compute direct dependencies and transitive reverse dependents up to ``max_hops``."""
        roots = [file_paths] if isinstance(file_paths, str) else list(file_paths)
        norm_roots = [r.replace("\\", "/").lstrip("./") for r in roots if r in self.files]

        direct_deps: set[str] = set()
        for r in norm_roots:
            direct_deps.update(self.dependencies.get(r, set()))

        transitive_dependents: list[str] = []
        visited: set[str] = set(norm_roots)
        queue: deque[tuple[str, int]] = deque((r, 0) for r in norm_roots)

        while queue:
            curr, depth = queue.popleft()
            if depth >= max_hops:
                continue
            for dep in sorted(self.dependents.get(curr, ())):
                if dep not in visited:
                    visited.add(dep)
                    transitive_dependents.append(dep)
                    queue.append((dep, depth + 1))

        return {
            "targets": norm_roots,
            "direct_dependencies": sorted(direct_deps - set(norm_roots)),
            "direct_dependents": sorted(
                {d for r in norm_roots for d in self.dependents.get(r, ())} - set(norm_roots)
            ),
            "transitive_dependents": transitive_dependents,
        }
