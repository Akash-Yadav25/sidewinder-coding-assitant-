"""Unit tests for the AST symbol indexer and RepoMap."""

from __future__ import annotations

from pathlib import Path

from coder_agent.indexer.repomap import RepoMap
from coder_agent.indexer.symbols import extract_symbols_from_file


def test_extract_python_symbols(tmp_path: Path):
    code = """
import os
from math import sqrt

class Calculator:
    \"\"\"A simple calculator.\"\"\"
    def add(self, a, b):
        return a + b

async def fetch_data(url: str):
    \"\"\"Fetch remote data.\"\"\"
    pass
"""
    f = tmp_path / "calc.py"
    f.write_text(code, encoding="utf-8")

    symbols = extract_symbols_from_file(f, tmp_path)
    assert symbols.language == "python"
    assert "os" in symbols.imports
    assert "math" in symbols.imports

    names = {s.name for s in symbols.symbols}
    assert "Calculator" in names
    assert "Calculator.add" in names
    assert "fetch_data" in names

    calc_sym = next(s for s in symbols.symbols if s.name == "Calculator")
    assert calc_sym.docstring == "A simple calculator."


def test_extract_typescript_symbols(tmp_path: Path):
    code = """
import { Request, Response } from 'express';

export interface User {
    id: string;
}

export function getUser(id: string): User {
    return { id };
}

export const deleteUser = async (id: string) => {
    return true;
};
"""
    f = tmp_path / "service.ts"
    f.write_text(code, encoding="utf-8")

    symbols = extract_symbols_from_file(f, tmp_path)
    assert symbols.language == "typescript"
    assert "express" in symbols.imports

    names = {s.name for s in symbols.symbols}
    assert "User" in names
    assert "getUser" in names
    assert "deleteUser" in names


def test_repomap_generation(tmp_path: Path):
    (tmp_path / "app.py").write_text("import models\ndef main(): pass\n", encoding="utf-8")
    (tmp_path / "models.py").write_text("class User: pass\nclass Order: pass\n", encoding="utf-8")

    rm = RepoMap(project_dir=tmp_path, max_tokens=1000)
    map_str = rm.build_map()

    assert "## Key Repository Symbols & Architecture:" in map_str
    assert "models.py" in map_str
    assert "class **User**" in map_str
    assert "app.py" in map_str
    assert "fn `main()`" in map_str


def test_incremental_sqlite_index_skips_unchanged_files(tmp_path: Path):
    from coder_agent.indexer.incremental import IncrementalIndexManager
    from coder_agent.storage.db import SessionStore

    (tmp_path / "alpha.py").write_text("def a(): return 1\n", encoding="utf-8")
    (tmp_path / "beta.py").write_text("from alpha import a\ndef b(): return a()\n", encoding="utf-8")

    store = SessionStore(tmp_path)
    calls: list[str] = []

    def spy_extract(p: Path, root: Path):
        calls.append(p.name)
        return extract_symbols_from_file(p, root)

    mgr1 = IncrementalIndexManager(tmp_path, storage=store, extractor=spy_extract)
    res1 = mgr1.sync()
    assert res1.parsed_count == 2
    assert res1.cached_count == 0
    assert sorted(calls) == ["alpha.py", "beta.py"]

    # Re-create manager with persisted SQLite store: zero files should be re-parsed
    calls.clear()
    mgr2 = IncrementalIndexManager(tmp_path, storage=store, extractor=spy_extract)
    res2 = mgr2.sync()
    assert res2.parsed_count == 0
    assert res2.cached_count == 2
    assert calls == []

    # Edit beta.py: only beta.py is re-parsed
    (tmp_path / "beta.py").write_text("from alpha import a\ndef b2(): return a() + 1\n", encoding="utf-8")
    res3 = mgr2.sync()
    assert res3.parsed_count == 1
    assert res3.cached_count == 1
    assert calls == ["beta.py"]
    assert any(s.name == "b2" for s in res3.files["beta.py"].symbols)

    # Delete alpha.py: deleted entry pruned from SQLite
    (tmp_path / "alpha.py").unlink()
    res4 = mgr2.sync()
    assert res4.deleted_count == 1
    assert "alpha.py" not in res4.files
    assert "alpha.py" not in store.load_file_index()
