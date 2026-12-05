"""Local filesystem DataSource implementation."""

from __future__ import annotations

import os
from pathlib import Path

from eval_viewer.datasource.base import DataSource, FileEntry, normalize_rel_path


class LocalDataSource(DataSource):
    """Reads evaluation files directly from a local directory."""

    def __init__(self, root_dir: str | Path) -> None:
        self.root = Path(root_dir).expanduser().resolve()
        if not self.root.exists():
            raise FileNotFoundError(f"Directory does not exist: {self.root}")
        if not self.root.is_dir():
            raise NotADirectoryError(f"Path is not a directory: {self.root}")

    @property
    def root_display(self) -> str:
        return str(self.root)

    def _resolve(self, rel_path: str) -> Path:
        norm = normalize_rel_path(rel_path)
        target = (self.root / norm).resolve() if norm else self.root
        if target != self.root and self.root not in target.parents:
            raise ValueError(f"Resolved path escapes root: {rel_path!r}")
        return target

    def list_dir(self, rel_path: str = "") -> list[FileEntry]:
        target = self._resolve(rel_path)
        norm_parent = normalize_rel_path(rel_path)
        entries: list[FileEntry] = []
        for child in sorted(target.iterdir(), key=lambda p: p.name):
            if child.name.startswith(".") or child.name == "__pycache__":
                continue
            stat = child.stat()
            child_rel = f"{norm_parent}/{child.name}" if norm_parent else child.name
            entries.append(
                FileEntry(
                    path=child_rel,
                    name=child.name,
                    is_dir=child.is_dir(),
                    size=0 if child.is_dir() else stat.st_size,
                    mtime=stat.st_mtime,
                )
            )
        return entries

    def walk(self, rel_path: str = "") -> list[FileEntry]:
        start = self._resolve(rel_path)
        entries: list[FileEntry] = []
        for current_root, dirnames, filenames in os.walk(start):
            dirnames[:] = sorted(d for d in dirnames if not d.startswith(".") and d != "__pycache__")
            filenames = sorted(f for f in filenames if not f.startswith("."))
            current_path = Path(current_root)
            for d in dirnames:
                full = current_path / d
                rel = full.relative_to(self.root).as_posix()
                st = full.stat()
                entries.append(FileEntry(path=rel, name=d, is_dir=True, size=0, mtime=st.st_mtime))
            for f in filenames:
                full = current_path / f
                rel = full.relative_to(self.root).as_posix()
                st = full.stat()
                entries.append(FileEntry(path=rel, name=f, is_dir=False, size=st.st_size, mtime=st.st_mtime))
        return entries

    def exists(self, rel_path: str) -> bool:
        try:
            return self._resolve(rel_path).exists()
        except ValueError:
            return False

    def is_dir(self, rel_path: str) -> bool:
        try:
            return self._resolve(rel_path).is_dir()
        except ValueError:
            return False

    def read_bytes(self, rel_path: str) -> bytes:
        return self._resolve(rel_path).read_bytes()

    def materialize_local(self, rel_path: str) -> Path:
        target = self._resolve(rel_path)
        if not target.is_file():
            raise FileNotFoundError(f"File not found: {target}")
        return target
