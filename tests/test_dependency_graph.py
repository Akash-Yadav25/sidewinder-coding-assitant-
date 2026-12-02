"""Unit tests for DependencyGraph, Personalized PageRank, and blast radius."""

from __future__ import annotations

from pathlib import Path

from coder_agent.indexer.graph import DependencyGraph
from coder_agent.indexer.incremental import IncrementalIndexManager
from coder_agent.indexer.repomap import RepoMap


def test_python_relative_and_package_import_resolution(tmp_path: Path):
    pkg = tmp_path / "pkg"
    sub = pkg / "sub"
    sub.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "models.py").write_text("class Item: pass\n", encoding="utf-8")
    (sub / "__init__.py").write_text("", encoding="utf-8")
    (sub / "service.py").write_text(
        "from ..models import Item\ndef build_item():\n    return Item()\n",
        encoding="utf-8",
    )
    (tmp_path / "main.py").write_text(
        "from pkg.sub.service import build_item\ndef run():\n    return build_item()\n",
        encoding="utf-8",
    )

    mgr = IncrementalIndexManager(tmp_path)
    sync_res = mgr.sync()
    graph = DependencyGraph(sync_res.files)

    assert "pkg/models.py" in graph.dependencies["pkg/sub/service.py"]
    assert "pkg/sub/service.py" in graph.dependencies["main.py"]
    assert "pkg/sub/service.py" in graph.dependents["pkg/models.py"]

    radius = graph.blast_radius("pkg/models.py", max_hops=2)
    assert "pkg/sub/service.py" in radius["direct_dependents"]
    assert "main.py" in radius["transitive_dependents"]


def test_typescript_relative_import_resolution(tmp_path: Path):
    src = tmp_path / "src"
    utils = src / "utils"
    utils.mkdir(parents=True)
    (utils / "index.ts").write_text("export function formatId(x: string) { return x; }\n", encoding="utf-8")
    (src / "app.ts").write_text("import { formatId } from './utils';\nexport function run() { return formatId('1'); }\n", encoding="utf-8")

    mgr = IncrementalIndexManager(tmp_path)
    graph = DependencyGraph(mgr.sync().files)
    assert "src/utils/index.ts" in graph.dependencies["src/app.ts"]


def test_personalized_pagerank_prioritizes_hub_and_task_seed(tmp_path: Path):
    (tmp_path / "core_hub.py").write_text("class CoreToken: pass\n", encoding="utf-8")
    (tmp_path / "billing.py").write_text("def compute_invoice(): pass\n", encoding="utf-8")
    (tmp_path / "consumer_a.py").write_text("from core_hub import CoreToken\ndef a(): return CoreToken()\n", encoding="utf-8")
    (tmp_path / "consumer_b.py").write_text("from core_hub import CoreToken\ndef b(): return CoreToken()\n", encoding="utf-8")

    mgr = IncrementalIndexManager(tmp_path)
    graph = DependencyGraph(mgr.sync().files)

    uniform = graph.personalized_pagerank()
    assert uniform["core_hub.py"] > uniform["billing.py"]

    seeded = graph.personalized_pagerank(seed_weights={"billing.py": 10.0})
    assert seeded["billing.py"] > seeded["consumer_a.py"]

    rm = RepoMap(tmp_path, max_tokens=200)
    focused_map = rm.build_map(requirement="Fix bug inside compute_invoice billing")
    assert "billing.py" in focused_map


def test_impact_analyzer_and_safeguards(tmp_path: Path):
    from coder_agent.config import Config
    from coder_agent.execution_state import ToolPhasePolicy
    from coder_agent.indexer.impact import TestImpactAnalyzer
    from coder_agent.safety import SafetyGuard
    from coder_agent.tools import code_dependencies
    from coder_agent.ui import UI

    pkg = tmp_path / "pkg"
    tests_dir = tmp_path / "tests"
    pkg.mkdir()
    tests_dir.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "alpha.py").write_text("def compute_alpha(): return 1\n", encoding="utf-8")
    (pkg / "orphan.py").write_text("def hidden_fn(): return 2\n", encoding="utf-8")
    (tests_dir / "conftest.py").write_text("", encoding="utf-8")
    (tests_dir / "test_alpha.py").write_text(
        "from pkg.alpha import compute_alpha\ndef test_a(): assert compute_alpha() == 1\n",
        encoding="utf-8",
    )

    analyzer = TestImpactAnalyzer(tmp_path)

    # High-confidence impacted test match
    res_alpha = analyzer.analyze(["pkg/alpha.py"])
    assert not res_alpha.fallback_to_full_suite
    assert res_alpha.confidence == "high"
    assert res_alpha.impacted_tests == ["tests/test_alpha.py"]

    # Unmapped module -> full-suite fallback safeguard
    res_orphan = analyzer.analyze(["pkg/orphan.py"])
    assert res_orphan.fallback_to_full_suite is True
    assert res_orphan.confidence == "low"

    # Mixed confident + unmapped -> still falls back to full suite
    res_mixed = analyzer.analyze(["pkg/alpha.py", "pkg/orphan.py"])
    assert res_mixed.fallback_to_full_suite is True

    # Shared conftest.py / __init__.py -> full-suite fallback
    assert analyzer.analyze(["tests/conftest.py"]).fallback_to_full_suite is True
    assert analyzer.analyze(["pkg/__init__.py"]).fallback_to_full_suite is True

    # Read-only inspect_dependencies tool is allowed in PLAN phase and reports impact
    allowed_plan = ToolPhasePolicy.allowed_tools_for_phase("PLAN", enforce=True)
    assert allowed_plan is not None and "inspect_dependencies" in allowed_plan

    cfg = Config(project_dir=str(tmp_path), approval_mode="never")
    tool_res = code_dependencies.execute(
        {"path": "pkg/alpha.py", "depth": 2},
        project_dir=str(tmp_path),
        safety=SafetyGuard(cfg),
        ui=UI(use_colors=False),
        config=cfg,
    )
    assert not tool_res.is_error
    assert "tests/test_alpha.py" in tool_res.content
    assert "Direct Dependents: tests/test_alpha.py" in tool_res.content
