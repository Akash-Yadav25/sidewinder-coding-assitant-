"""Read-only workspace dependency and test-impact inspection tool."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from coder_agent.indexer.graph import DependencyGraph
from coder_agent.indexer.impact import TestImpactAnalyzer
from coder_agent.indexer.incremental import IncrementalIndexManager
from coder_agent.types import ToolResult

if TYPE_CHECKING:
    from coder_agent.config import Config
    from coder_agent.safety import SafetyGuard
    from coder_agent.ui import UI


def execute(
    input_args: dict[str, Any],
    project_dir: str,
    safety: SafetyGuard,
    ui: UI,
    config: Config,
) -> ToolResult:
    """Inspect resolved imports, transitive blast radius, and impacted test files."""
    raw_paths: list[str] = []
    if isinstance(input_args.get("paths"), list):
        raw_paths.extend(str(p) for p in input_args["paths"] if p)
    if input_args.get("path"):
        raw_paths.append(str(input_args["path"]))

    depth = input_args.get("depth", 2)
    try:
        depth_int = max(1, min(5, int(depth)))
    except (TypeError, ValueError):
        depth_int = 2

    root_dir = Path(project_dir).resolve()
    normalized_targets: list[str] = []
    for raw in raw_paths:
        try:
            resolved = safety.validate_path(raw)
            normalized_targets.append(resolved.relative_to(root_dir).as_posix())
        except ValueError as e:
            return ToolResult(tool_use_id="", content=str(e), is_error=True)

    exclude_patterns = getattr(config, "exclude_patterns", [])
    mgr = IncrementalIndexManager(project_dir=root_dir, exclude_patterns=exclude_patterns)
    sync_res = mgr.sync()
    graph = DependencyGraph(sync_res.files)

    if not normalized_targets:
        # Summarize top hubs by dependent count if no specific paths requested
        top_hubs = sorted(
            graph.files.keys(),
            key=lambda p: (-len(graph.dependents.get(p, ())), p),
        )[:10]
        lines = ["Repository Dependency Summary (Top Central Files):"]
        for hub in top_hubs:
            deps_out = len(graph.dependencies.get(hub, ()))
            deps_in = len(graph.dependents.get(hub, ()))
            lines.append(f"  - {hub} (used by {deps_in} files, imports {deps_out} files)")
        return ToolResult(tool_use_id="", content="\n".join(lines), is_error=False)

    radius = graph.blast_radius(normalized_targets, max_hops=depth_int)
    analyzer = TestImpactAnalyzer(project_dir=root_dir, graph=graph, exclude_patterns=exclude_patterns)
    impact = analyzer.analyze(normalized_targets, max_hops=depth_int)

    lines = [f"Dependency & Impact Analysis for: {', '.join(normalized_targets)} (depth={depth_int})"]
    if not radius["targets"]:
        lines.append("Note: Target file(s) not present in indexed code files (may be non-code or untracked).")

    lines.append(
        "Direct Imports: "
        + (", ".join(radius["direct_dependencies"]) if radius["direct_dependencies"] else "(none)")
    )
    lines.append(
        "Direct Dependents: "
        + (", ".join(radius["direct_dependents"]) if radius["direct_dependents"] else "(none)")
    )
    lines.append(
        f"Transitive Dependents (<= {depth_int} hops): "
        + (", ".join(radius["transitive_dependents"]) if radius["transitive_dependents"] else "(none)")
    )

    lines.append(
        f"Test Impact Confidence: {impact.confidence} (score={impact.confidence_score}, "
        f"fallback_to_full_suite={impact.fallback_to_full_suite})"
    )
    if impact.impacted_tests:
        lines.append("Impacted Tests:")
        for t in impact.impacted_tests:
            why = "; ".join(impact.reasons.get(t, []))
            suffix = f" ({why})" if why else ""
            lines.append(f"  - {t}{suffix}")
    else:
        lines.append("Impacted Tests: (none confidently isolated)")

    if impact.fallback_to_full_suite and impact.fallback_reason:
        lines.append(f"Safeguard Recommendation: {impact.fallback_reason}")

    return ToolResult(tool_use_id="", content="\n".join(lines), is_error=False)
