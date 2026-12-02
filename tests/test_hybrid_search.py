"""Unit tests for HybridCodeSearch."""

from __future__ import annotations

from pathlib import Path

from coder_agent.indexer.search import HybridCodeSearch


def test_hybrid_search_symbol_and_content(tmp_path: Path):
    # Setup test workspace
    py_file = tmp_path / "math_service.py"
    py_file.write_text(
        "class MathEngine:\n"
        "    def calculate_tax(self, amount: float) -> float:\n"
        "        # internal calculation constant\n"
        "        rate = 0.15\n"
        "        return amount * rate\n",
        encoding="utf-8",
    )

    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("Here are calculation notes for reference.\n", encoding="utf-8")

    searcher = HybridCodeSearch(tmp_path)
    searcher.index()

    # Search for symbol name
    results_sym = searcher.search("calculate_tax")
    assert len(results_sym) > 0
    top = results_sym[0]
    assert top.path == "math_service.py"
    assert "calculate_tax" in top.matched_name
    assert top.score >= 5.0
    assert "calculate_tax" in top.snippet

    # Search for lexical content
    results_txt = searcher.search("calculation")
    assert len(results_txt) >= 1
    paths = [r.path for r in results_txt]
    assert "notes.txt" in paths or "math_service.py" in paths


def test_hybrid_search_empty_and_no_match(tmp_path: Path):
    searcher = HybridCodeSearch(tmp_path)
    assert searcher.search("") == []
    assert searcher.search("nonexistent_symbol_12345") == []


def test_hybrid_search_respects_excludes(tmp_path: Path):
    git_dir = tmp_path / ".git"
    git_dir.mkdir()
    (git_dir / "secret_file.py").write_text("def secret(): pass\n", encoding="utf-8")

    searcher = HybridCodeSearch(tmp_path)
    res = searcher.search("secret")
    assert len(res) == 0


def test_identifier_bm25_graph_boost_and_pluggable_scorer(tmp_path: Path):
    from coder_agent.indexer.search import SearchResult

    (tmp_path / "execution_state.py").write_text(
        "class ExecutionStateManager:\n    '''Manages FSM transitions.'''\n    def transition(self): pass\n",
        encoding="utf-8",
    )
    (tmp_path / "runner.py").write_text(
        "from execution_state import ExecutionStateManager\n"
        "def run_loop():\n    return ExecutionStateManager()\n",
        encoding="utf-8",
    )
    (tmp_path / "notes.py").write_text(
        "def unrelated_helper():\n    # execution note\n    return 1\n",
        encoding="utf-8",
    )

    searcher = HybridCodeSearch(tmp_path)
    # Multi-word natural query matches CamelCase class via identifier splitting
    res = searcher.search("execution state", mode="hybrid")
    assert res
    assert res[0].path == "execution_state.py"
    assert "ExecutionStateManager" in res[0].matched_name

    # Symbol-only mode excludes raw BM25 content docs
    (tmp_path / "readme.md").write_text("execution state docs\n", encoding="utf-8")
    searcher.refresh_file("readme.md")
    sym_only = searcher.search("execution state", mode="symbol")
    assert all(r.path != "readme.md" for r in sym_only)

    # Pluggable external scorer (e.g., future EmbeddingScorer) works cleanly without altering search engine
    class MockEmbeddingScorer:
        name = "mock_embedding"

        def index_documents(self, docs, graph=None):
            self.paths = set(docs.keys())

        def score_query(self, query, query_tokens):
            if "notes.py" in self.paths and "semantic" in query.lower():
                return [
                    SearchResult(
                        path="notes.py",
                        line=1,
                        match_type="embedding",
                        matched_name="unrelated_helper",
                        snippet="semantic vector hit",
                        score=20.0,
                    )
                ]
            return []

    searcher.register_scorer(MockEmbeddingScorer(), weight=1.0)
    semantic_hits = searcher.search("semantic match")
    assert semantic_hits and semantic_hits[0].path == "notes.py"
    assert semantic_hits[0].match_type == "embedding"
