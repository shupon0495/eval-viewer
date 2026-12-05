"""Abstract data source interface for local and remote (SSH/SFTP) evaluation files."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path, PurePosixPath


@dataclass(frozen=True)
class FileEntry:
    """Metadata for a file or directory within a DataSource."""

    path: str
    name: str
    is_dir: bool
    size: int = 0
    mtime: float = 0.0

    @property
    def suffix(self) -> str:
        return PurePosixPath(self.name).suffix.lower()


def normalize_rel_path(rel_path: str) -> str:
    """Normalize a relative POSIX path and prevent parent directory traversal."""
    cleaned = rel_path.replace("\\", "/").strip()
    if not cleaned or cleaned == ".":
        return ""
    parts = [p for p in PurePosixPath(cleaned).parts if p not in ("", ".", "/")]
    if any(p == ".." for p in parts):
        raise ValueError(f"Path traversal is not allowed: {rel_path!r}")
    return "/".join(parts)


class DataSource(ABC):
    """Abstract filesystem interface so parsers and UI work identically on local or SSH files."""

    @property
    @abstractmethod
    def root_display(self) -> str:
        """Human-readable representation of the configured root location."""

    @abstractmethod
    def list_dir(self, rel_path: str = "") -> list[FileEntry]:
        """List direct children of a directory."""

    @abstractmethod
    def walk(self, rel_path: str = "") -> list[FileEntry]:
        """Recursively list all entries under a directory (skipping hidden files/dirs)."""

    @abstractmethod
    def exists(self, rel_path: str) -> bool:
        """Return True if the path exists."""

    @abstractmethod
    def is_dir(self, rel_path: str) -> bool:
        """Return True if the path exists and is a directory."""

    @abstractmethod
    def read_bytes(self, rel_path: str) -> bytes:
        """Read full binary contents of a file."""

    def read_text(self, rel_path: str, encoding: str = "utf-8") -> str:
        """Read full UTF-8 text contents of a file."""
        return self.read_bytes(rel_path).decode(encoding, errors="replace")

    def read_texts_batch(self, rel_paths: list[str], encoding: str = "utf-8") -> dict[str, str]:
        """Read multiple text files in one logical batch (overridden by SSHDataSource for speed)."""
        results: dict[str, str] = {}
        for p in rel_paths:
            norm = normalize_rel_path(p)
            if not norm or norm in results:
                continue
            try:
                results[norm] = self.read_text(norm, encoding=encoding)
            except OSError:
                continue
        return results

    @abstractmethod
    def materialize_local(self, rel_path: str) -> Path:
        """Return a local Path for a file (zero-copy for local, cached download for remote)."""

    def close(self) -> None:
        """Release any underlying resources (e.g. SSH connections)."""

    def __enter__(self) -> "DataSource":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
