"""Incremental repository file indexing with optional SQLite persistence."""

from __future__ import annotations

import fnmatch
import hashlib
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Callable

from coder_agent.indexer.symbols import FileSymbols, Symbol, extract_symbols_from_file
from coder_agent.storage.models import FileIndexRecord

if TYPE_CHECKING:
    from coder_agent.storage.db import SessionStore

SUPPORTED_SOURCE_EXTENSIONS = {".py", ".ts", ".tsx", ".js", ".jsx", ".go", ".rs"}


def _is_excluded(path: Path, base_dir: Path, exclude_patterns: list[str]) -> bool:
    """Check if file or directory matches any exclusion pattern."""
    rel = path.relative_to(base_dir).as_posix()
    name = path.name

    for pat in exclude_patterns:
        if fnmatch.fnmatch(name, pat) or fnmatch.fnmatch(rel, pat):
            return True
        for part in path.parts:
            if fnmatch.fnmatch(part, pat):
                return True
    return False


@dataclass
class IndexSyncResult:
    """Result summary from an incremental workspace index sync."""

    files: dict[str, FileSymbols] = field(default_factory=dict)
    parsed_count: int = 0
    cached_count: int = 0
    deleted_count: int = 0


def _normalize_rel_path(path: Path, root_dir: Path) -> str:
    try:
        return path.relative_to(root_dir).as_posix()
    except ValueError:
        return path.as_posix()


def _record_to_file_symbols(record: FileIndexRecord) -> FileSymbols:
    symbols = [
        Symbol(
            name=str(s.get("name", "")),
            kind=str(s.get("kind", "function")),
            line=int(s.get("line", 1)),
            signature=str(s.get("signature", "")),
            docstring=str(s.get("docstring", "")),
        )
        for s in record.symbols
    ]
    rel_imps: list[tuple[int, str, list[str]]] = [
        (int(item[0]), str(item[1]), [str(x) for x in item[2]])
        for item in record.relative_imports
        if isinstance(item, (list, tuple)) and len(item) >= 3
    ]
    return FileSymbols(
        path=record.rel_path,
        language=record.language,
        imports=list(record.imports),
        symbols=symbols,
        relative_imports=rel_imps,
        references=list(record.references),
    )


def _file_symbols_to_record(
    fs: FileSymbols,
    rel_path: str,
    mtime_ns: int,
    size_bytes: int,
    sha256_hex: str,
) -> FileIndexRecord:
    return FileIndexRecord(
        rel_path=rel_path,
        mtime_ns=mtime_ns,
        size_bytes=size_bytes,
        content_sha256=sha256_hex,
        language=fs.language,
        imports=list(fs.imports),
        relative_imports=[[lvl, mod, list(names)] for lvl, mod, names in fs.relative_imports],
        symbols=[
            {
                "name": s.name,
                "kind": s.kind,
                "line": s.line,
                "signature": s.signature,
                "docstring": s.docstring,
            }
            for s in fs.symbols
        ],
        references=list(fs.references),
        updated_at=time.time(),
    )


class IncrementalIndexManager:
    """Maintains an up-to-date symbol index across edits via mtime/size/SHA-256 checks."""

    def __init__(
        self,
        project_dir: str | Path,
        exclude_patterns: list[str] | None = None,
        storage: SessionStore | None = None,
        extractor: Callable[[Path, Path], FileSymbols] | None = None,
    ):
        self.project_dir = Path(project_dir).resolve()
        self.exclude_patterns = exclude_patterns or []
        self.storage = storage
        self._extractor = extractor
        self._records: dict[str, FileIndexRecord] = {}
        self._loaded_from_db = False

    def _ensure_loaded(self) -> None:
        if self._loaded_from_db:
            return
        self._loaded_from_db = True
        if self.storage is not None:
            try:
                self._records = self.storage.load_file_index()
            except Exception:
                self._records = {}

    def _parse_file(self, path: Path) -> FileSymbols:
        fn = self._extractor or extract_symbols_from_file
        return fn(path, self.project_dir)

    def collect_source_files(self) -> list[Path]:
        """Collect supported, non-excluded source files in workspace."""
        source_files: list[Path] = []
        if not self.project_dir.exists():
            return source_files

        for item in sorted(self.project_dir.rglob("*")):
            if not item.is_file():
                continue
            if item.suffix.lower() not in SUPPORTED_SOURCE_EXTENSIONS:
                continue
            if _is_excluded(item, self.project_dir, self.exclude_patterns):
                continue
            rel = item.relative_to(self.project_dir)
            if any(part.startswith(".") for part in rel.parts):
                continue
            source_files.append(item)
        return source_files

    @staticmethod
    def _file_sha256(path: Path) -> str:
        try:
            return hashlib.sha256(path.read_bytes()).hexdigest()
        except Exception:
            return ""

    def sync(self, force_paths: set[str] | None = None) -> IndexSyncResult:
        """Synchronize workspace files incrementally and return ``{rel_path: FileSymbols}``."""
        self._ensure_loaded()
        force_norm = {p.replace("\\", "/").lstrip("./") for p in (force_paths or set())}

        files = self.collect_source_files()
        seen_paths: set[str] = set()
        upserts: list[FileIndexRecord] = []
        parsed_count = 0
        cached_count = 0

        for f in files:
            rel_path = _normalize_rel_path(f, self.project_dir)
            seen_paths.add(rel_path)

            try:
                st = f.stat()
                mtime_ns = int(st.st_mtime_ns)
                size_bytes = int(st.st_size)
            except OSError:
                continue

            cached = self._records.get(rel_path)
            if (
                cached is not None
                and rel_path not in force_norm
                and cached.mtime_ns == mtime_ns
                and cached.size_bytes == size_bytes
            ):
                cached_count += 1
                continue

            sha = self._file_sha256(f)
            if (
                cached is not None
                and rel_path not in force_norm
                and cached.content_sha256
                and cached.content_sha256 == sha
            ):
                # Touch/metadata changed without content delta: refresh stat metadata only
                cached.mtime_ns = mtime_ns
                cached.size_bytes = size_bytes
                cached.updated_at = time.time()
                upserts.append(cached)
                cached_count += 1
                continue

            fs = self._parse_file(f)
            fs.path = rel_path
            rec = _file_symbols_to_record(fs, rel_path, mtime_ns, size_bytes, sha)
            self._records[rel_path] = rec
            upserts.append(rec)
            parsed_count += 1

        deleted_paths = [p for p in list(self._records.keys()) if p not in seen_paths]
        for dp in deleted_paths:
            self._records.pop(dp, None)

        if self.storage is not None:
            if upserts:
                self.storage.upsert_file_index_batch(upserts)
            if deleted_paths:
                self.storage.delete_file_index_paths(deleted_paths)

        symbols_map = {
            rel: _record_to_file_symbols(rec) for rel, rec in sorted(self._records.items())
        }
        return IndexSyncResult(
            files=symbols_map,
            parsed_count=parsed_count,
            cached_count=cached_count,
            deleted_count=len(deleted_paths),
        )

    def refresh_path(self, file_path: str | Path) -> FileSymbols | None:
        """Incrementally re-index a single modified or newly created file."""
        self._ensure_loaded()
        p = Path(file_path)
        if not p.is_absolute():
            p = (self.project_dir / p).resolve()
        if not p.is_file() or p.suffix.lower() not in SUPPORTED_SOURCE_EXTENSIONS:
            return None
        if _is_excluded(p, self.project_dir, self.exclude_patterns):
            return None
        rel_path = _normalize_rel_path(p, self.project_dir)
        try:
            st = p.stat()
            mtime_ns = int(st.st_mtime_ns)
            size_bytes = int(st.st_size)
        except OSError:
            return None

        sha = self._file_sha256(p)
        fs = self._parse_file(p)
        fs.path = rel_path
        rec = _file_symbols_to_record(fs, rel_path, mtime_ns, size_bytes, sha)
        self._records[rel_path] = rec
        if self.storage is not None:
            self.storage.upsert_file_index_batch([rec])
        return fs

    def remove_path(self, file_path: str | Path) -> None:
        """Remove a deleted file from the index immediately."""
        self._ensure_loaded()
        p = Path(file_path)
        if p.is_absolute():
            rel_path = _normalize_rel_path(p, self.project_dir)
        else:
            rel_path = p.as_posix().lstrip("./")
        if rel_path in self._records:
            self._records.pop(rel_path, None)
            if self.storage is not None:
                self.storage.delete_file_index_paths([rel_path])
