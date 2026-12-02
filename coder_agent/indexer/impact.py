"""Confidence-gated test impact analysis mapping code changes to relevant test suites."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from coder_agent.indexer.graph import DependencyGraph
from coder_agent.indexer.incremental import SUPPORTED_SOURCE_EXTENSIONS, IncrementalIndexManager

if TYPE_CHECKING:
    from coder_agent.storage.db import SessionStore

_GLOBAL_FALLBACK_NAMES = {
    "conftest.py",
    "pyproject.toml",
    "setup.py",
    "setup.cfg",
    "pytest.ini",
    "tox.ini",
    "package.json",
    "tsconfig.json",
    "cargo.toml",
    "go.mod",
}

_DOC_EXTENSIONS = {".md", ".rst", ".txt", ".adoc"}


def is_test_file(rel_path: str) -> bool:
    """Return True if ``rel_path`` represents an executable test module rather than fixture config."""
    norm = rel_path.replace("\\", "/").lstrip("./")
    p = Path(norm)
    name_lower = p.name.lower()

    if name_lower in ("conftest.py", "__init__.py"):
        return False

    parts_lower = [part.lower() for part in p.parts]
    if p.suffix.lower() == ".py":
        if name_lower.startswith("test_") or name_lower.endswith("_test.py"):
            return True
        if "tests" in parts_lower or "test" in parts_lower:
            return True
        return False

    if name_lower.endswith((".test.ts", ".spec.ts", ".test.tsx", ".spec.tsx", ".test.js", ".spec.js", ".test.jsx", ".spec.jsx")):
        return True
    if name_lower.endswith("_test.go"):
        return True
    return False


def _canonical_module_stem(stem: str) -> str:
    s = stem.lower()
    if s.startswith("test_"):
        s = s[5:]
    if s.endswith("_test"):
        s = s[:-5]
    for suffix in (".test", ".spec"):
        if s.endswith(suffix):
            s = s[: -len(suffix)]
    return s


@dataclass
class ImpactAnalysisResult:
    """Confidence-annotated test selection result."""

    changed_files: list[str]
    impacted_tests: list[str]
    confidence: str  # "high" | "medium" | "low"
    confidence_score: float
    fallback_to_full_suite: bool
    fallback_reason: str = ""
    reasons: dict[str, list[str]] = field(default_factory=dict)


class TestImpactAnalyzer:
    """Maps edited workspace files & symbols to impacted tests with explicit safeguards."""

    def __init__(
        self,
        project_dir: str | Path,
        graph: DependencyGraph | None = None,
        exclude_patterns: list[str] | None = None,
        storage: SessionStore | None = None,
    ):
        self.project_dir = Path(project_dir).resolve()
        self.exclude_patterns = exclude_patterns or []
        if graph is not None:
            self.graph = graph
        else:
            mgr = IncrementalIndexManager(
                project_dir=self.project_dir,
                exclude_patterns=self.exclude_patterns,
                storage=storage,
            )
            self.graph = DependencyGraph(mgr.sync().files)

    def discover_test_files(self) -> list[str]:
        """Return sorted normalized test file paths present in the repository."""
        tests: set[str] = {p for p in self.graph.files if is_test_file(p)}
        # Also catch tests outside supported source index if any exist directly
        if self.project_dir.exists():
            for p in self.project_dir.rglob("*"):
                if not p.is_file():
                    continue
                try:
                    rel = p.relative_to(self.project_dir).as_posix()
                except ValueError:
                    continue
                if any(part.startswith(".") for part in Path(rel).parts):
                    continue
                if is_test_file(rel):
                    tests.add(rel)
        return sorted(tests)

    def analyze(
        self,
        changed_files: list[str],
        changed_symbols: list[str] | None = None,
        max_hops: int = 3,
    ) -> ImpactAnalysisResult:
        """Select impacted tests cleanly and enforce full-suite fallback when uncertain."""
        norm_changed: list[str] = []
        seen: set[str] = set()
        for raw in changed_files:
            if not raw:
                continue
            rel = raw.replace("\\", "/").lstrip("./")
            try:
                p = Path(raw)
                if p.is_absolute():
                    rel = p.resolve().relative_to(self.project_dir).as_posix()
            except ValueError:
                pass
            if rel not in seen:
                seen.add(rel)
                norm_changed.append(rel)

        all_tests = self.discover_test_files()
        if not norm_changed:
            return ImpactAnalysisResult(
                changed_files=[],
                impacted_tests=[],
                confidence="low",
                confidence_score=0.0,
                fallback_to_full_suite=True,
                fallback_reason="No modified files detected to narrow test scope.",
            )

        if not all_tests:
            return ImpactAnalysisResult(
                changed_files=norm_changed,
                impacted_tests=[],
                confidence="low",
                confidence_score=0.0,
                fallback_to_full_suite=True,
                fallback_reason="No test files discovered in workspace; falling back to full suite.",
            )

        # Safeguard check 1: shared configs / fixtures / package exports / unmapped assets
        for cf in norm_changed:
            cf_path = Path(cf)
            name_lower = cf_path.name.lower()
            suffix = cf_path.suffix.lower()
            if name_lower in _GLOBAL_FALLBACK_NAMES:
                return ImpactAnalysisResult(
                    changed_files=norm_changed,
                    impacted_tests=[],
                    confidence="low",
                    confidence_score=0.0,
                    fallback_to_full_suite=True,
                    fallback_reason=f"Shared configuration or fixture file '{cf}' changed; running full test suite.",
                )
            if name_lower == "__init__.py":
                return ImpactAnalysisResult(
                    changed_files=norm_changed,
                    impacted_tests=[],
                    confidence="low",
                    confidence_score=0.0,
                    fallback_to_full_suite=True,
                    fallback_reason=f"Package export file '{cf}' changed; running full test suite.",
                )
            if suffix not in SUPPORTED_SOURCE_EXTENSIONS and suffix not in _DOC_EXTENSIONS and not is_test_file(cf):
                return ImpactAnalysisResult(
                    changed_files=norm_changed,
                    impacted_tests=[],
                    confidence="low",
                    confidence_score=0.0,
                    fallback_to_full_suite=True,
                    fallback_reason=f"Non-code asset or config '{cf}' changed; running full test suite.",
                )

        # Ignore documentation-only changes only if everything was docs; otherwise match code
        code_or_test_changed = [
            cf for cf in norm_changed if Path(cf).suffix.lower() not in _DOC_EXTENSIONS
        ]
        if not code_or_test_changed:
            return ImpactAnalysisResult(
                changed_files=norm_changed,
                impacted_tests=[],
                confidence="low",
                confidence_score=0.0,
                fallback_to_full_suite=True,
                fallback_reason="Only documentation files were modified; running default suite if tests requested.",
            )

        if len(code_or_test_changed) > 8:
            return ImpactAnalysisResult(
                changed_files=norm_changed,
                impacted_tests=[],
                confidence="low",
                confidence_score=0.2,
                fallback_to_full_suite=True,
                fallback_reason=(
                    f"Broad change set ({len(code_or_test_changed)} files modified); "
                    "running complete test suite for safety."
                ),
            )

        reasons: dict[str, list[str]] = {}
        test_scores: dict[str, float] = {}
        matched_sources: set[str] = set()

        explicit_syms = {s.split(".")[-1] for s in (changed_symbols or []) if s}

        for cf in code_or_test_changed:
            if is_test_file(cf):
                matched_sources.add(cf)
                test_scores[cf] = max(test_scores.get(cf, 0.0), 1.0)
                reasons.setdefault(cf, []).append("test file modified directly")
                continue

            cf_matched = False

            # Signal 1: Direct or transitive dependency edge from test -> source
            radius = self.graph.blast_radius(cf, max_hops=max_hops)
            for dep in radius["transitive_dependents"]:
                if is_test_file(dep):
                    is_direct = dep in radius["direct_dependents"]
                    score = 0.95 if is_direct else 0.75
                    test_scores[dep] = max(test_scores.get(dep, 0.0), score)
                    edge_label = "directly imports" if is_direct else "transitively depends on"
                    reasons.setdefault(dep, []).append(f"{edge_label} '{cf}'")
                    cf_matched = True

            # Signal 2: Symbol definition -> test reference match
            fs = self.graph.files.get(cf)
            source_syms = set(explicit_syms)
            if fs:
                for sym in fs.symbols:
                    short = sym.name.split(".")[-1]
                    if len(short) >= 4 and not short.startswith("_"):
                        source_syms.add(short)
            if source_syms:
                for t_file in all_tests:
                    refs = self.graph.symbol_references.get(t_file, set())
                    overlap = sorted(source_syms & refs)
                    if overlap:
                        test_scores[t_file] = max(test_scores.get(t_file, 0.0), 0.8)
                        reasons.setdefault(t_file, []).append(
                            f"references symbol(s): {', '.join(overlap[:3])}"
                        )
                        cf_matched = True

            # Signal 3: Strong module naming match (e.g. execution_state.py -> test_execution_state.py)
            cf_stem = _canonical_module_stem(Path(cf).stem)
            if len(cf_stem) >= 3:
                for t_file in all_tests:
                    t_stem = _canonical_module_stem(Path(t_file).stem)
                    if t_stem == cf_stem or re.fullmatch(rf"{re.escape(cf_stem)}_\w+", t_stem):
                        test_scores[t_file] = max(test_scores.get(t_file, 0.0), 0.7)
                        reasons.setdefault(t_file, []).append(f"module name matches '{cf}'")
                        cf_matched = True

            if cf_matched:
                matched_sources.add(cf)

        # Safeguard check 2: Every modified non-doc source file must be confidently covered
        uncovered = [cf for cf in code_or_test_changed if cf not in matched_sources]
        if uncovered or not test_scores:
            return ImpactAnalysisResult(
                changed_files=norm_changed,
                impacted_tests=sorted(test_scores.keys()),
                confidence="low",
                confidence_score=0.25 if test_scores else 0.0,
                fallback_to_full_suite=True,
                fallback_reason=(
                    f"No confident test mapping for modified file(s): {', '.join(uncovered)}; "
                    "running full test suite."
                ),
                reasons=reasons,
            )

        best_score = max(test_scores.values())
        avg_score = sum(test_scores.values()) / len(test_scores)
        confidence = "high" if best_score >= 0.9 or len(reasons) > 0 and avg_score >= 0.75 else "medium"
        ranked_tests = sorted(
            test_scores.keys(),
            key=lambda p: (-test_scores[p], p),
        )
        return ImpactAnalysisResult(
            changed_files=norm_changed,
            impacted_tests=ranked_tests,
            confidence=confidence,
            confidence_score=round(avg_score, 3),
            fallback_to_full_suite=False,
            reasons=reasons,
        )
