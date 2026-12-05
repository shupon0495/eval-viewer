"""SSH/SFTP DataSource implementation with 1-RTT remote tree indexing and lazy local media cache."""

from __future__ import annotations

import hashlib
import posixpath
import shlex
import stat
import tempfile
from dataclasses import dataclass
from pathlib import Path

from eval_viewer.datasource.base import DataSource, FileEntry, normalize_rel_path


@dataclass(frozen=True)
class SSHConfig:
    """Connection parameters for SSHDataSource."""

    host: str
    remote_root: str
    username: str
    port: int = 22
    key_filename: str | None = None
    password: str | None = None
    timeout: float = 15.0


def parse_gnu_find_index(output: str) -> tuple[dict[str, list[FileEntry]], dict[str, FileEntry]]:
    """Parse `find -printf '%y\\t%P\\t%s\\t%T@\\n'` output into parent->children and path->entry maps."""
    by_parent: dict[str, list[FileEntry]] = {"": []}
    by_path: dict[str, FileEntry] = {}

    for raw_line in output.splitlines():
        parts = raw_line.split("\t")
        if len(parts) != 4:
            continue
        ftype, rel_raw, size_s, mtime_s = parts
        if not rel_raw:
            continue
        try:
            rel = normalize_rel_path(rel_raw)
        except ValueError:
            continue
        if not rel:
            continue
        seg_names = rel.split("/")
        if any(seg.startswith(".") or seg == "__pycache__" for seg in seg_names):
            continue

        is_dir = ftype == "d"
        try:
            size = 0 if is_dir else int(size_s)
        except ValueError:
            size = 0
        try:
            mtime = float(mtime_s)
        except ValueError:
            mtime = 0.0

        entry = FileEntry(
            path=rel,
            name=seg_names[-1],
            is_dir=is_dir,
            size=size,
            mtime=mtime,
        )
        parent = "/".join(seg_names[:-1])
        by_parent.setdefault(parent, []).append(entry)
        if is_dir:
            by_parent.setdefault(rel, [])
        by_path[rel] = entry

    for children in by_parent.values():
        children.sort(key=lambda e: e.name)

    return by_parent, by_path


class SSHDataSource(DataSource):
    """Reads evaluation files over SFTP with 1-RTT remote tree indexing and lazy local video cache."""

    def __init__(self, config: SSHConfig, cache_dir: str | Path | None = None) -> None:
        try:
            import paramiko  # type: ignore[import-untyped]
        except ImportError as exc:
            raise ImportError(
                "SSHDataSource requires 'paramiko'. Install it with: uv sync --extra ssh"
            ) from exc

        self.config = config
        self._remote_root = config.remote_root.rstrip("/") or "/"
        self._cache_root = (
            Path(cache_dir).expanduser().resolve()
            if cache_dir is not None
            else Path(tempfile.gettempdir()) / "eval_viewer_ssh_cache"
        )
        self._cache_root.mkdir(parents=True, exist_ok=True)

        client = paramiko.SSHClient()
        client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        connect_kwargs: dict = {
            "hostname": config.host,
            "port": config.port,
            "username": config.username,
            "timeout": config.timeout,
        }
        if config.key_filename:
            connect_kwargs["key_filename"] = str(Path(config.key_filename).expanduser())
        if config.password:
            connect_kwargs["password"] = config.password

        client.connect(**connect_kwargs)
        self._client = client
        self._sftp = client.open_sftp()

        self._indexed = False
        self._dir_index: dict[str, list[FileEntry]] = {}
        self._entry_index: dict[str, FileEntry] = {}
        self._build_remote_tree_index()

    def _build_remote_tree_index(self) -> None:
        """Attempt 1-RTT directory indexing via GNU `find -printf`; gracefully fall back to SFTP."""
        quoted_root = shlex.quote(self._remote_root)
        cmd = f"find {quoted_root} -mindepth 1 -maxdepth 10 -not -path '*/.*' -printf '%y\\t%P\\t%s\\t%T@\\n'"
        try:
            _stdin, stdout, _stderr = self._client.exec_command(cmd, timeout=self.config.timeout)
            exit_code = stdout.channel.recv_exit_status()
            if exit_code == 0:
                text = stdout.read().decode("utf-8", errors="replace")
                self._dir_index, self._entry_index = parse_gnu_find_index(text)
                self._indexed = True
        except Exception:
            self._indexed = False

    @property
    def root_display(self) -> str:
        return f"ssh://{self.config.username}@{self.config.host}:{self.config.port}{self._remote_root}"

    def _remote_path(self, rel_path: str) -> str:
        norm = normalize_rel_path(rel_path)
        return posixpath.join(self._remote_root, norm) if norm else self._remote_root

    def list_dir(self, rel_path: str = "") -> list[FileEntry]:
        norm_parent = normalize_rel_path(rel_path)
        if self._indexed:
            return list(self._dir_index.get(norm_parent, []))

        if norm_parent in self._dir_index:
            return list(self._dir_index[norm_parent])

        remote = self._remote_path(norm_parent)
        entries: list[FileEntry] = []
        for attr in sorted(self._sftp.listdir_attr(remote), key=lambda a: a.filename):
            if attr.filename.startswith(".") or attr.filename == "__pycache__":
                continue
            is_dir = stat.S_ISDIR(attr.st_mode or 0)
            child_rel = f"{norm_parent}/{attr.filename}" if norm_parent else attr.filename
            entry = FileEntry(
                path=child_rel,
                name=attr.filename,
                is_dir=is_dir,
                size=0 if is_dir else int(attr.st_size or 0),
                mtime=float(attr.st_mtime or 0.0),
            )
            entries.append(entry)
            self._entry_index[child_rel] = entry
        self._dir_index[norm_parent] = entries
        return list(entries)

    def walk(self, rel_path: str = "") -> list[FileEntry]:
        norm = normalize_rel_path(rel_path)
        if self._indexed:
            prefix = f"{norm}/" if norm else ""
            return [
                entry
                for path, entry in sorted(self._entry_index.items())
                if (not prefix or path.startswith(prefix))
            ]

        result: list[FileEntry] = []
        for entry in self.list_dir(norm):
            result.append(entry)
            if entry.is_dir:
                result.extend(self.walk(entry.path))
        return result

    def exists(self, rel_path: str) -> bool:
        norm = normalize_rel_path(rel_path)
        if not norm:
            return True
        if self._indexed:
            return norm in self._entry_index
        try:
            self._sftp.stat(self._remote_path(norm))
            return True
        except OSError:
            return False

    def is_dir(self, rel_path: str) -> bool:
        norm = normalize_rel_path(rel_path)
        if not norm:
            return True
        if self._indexed:
            ent = self._entry_index.get(norm)
            return bool(ent and ent.is_dir)
        try:
            st = self._sftp.stat(self._remote_path(norm))
            return stat.S_ISDIR(st.st_mode or 0)
        except OSError:
            return False

    def read_bytes(self, rel_path: str) -> bytes:
        with self._sftp.open(self._remote_path(rel_path), "rb") as f:
            return f.read()

    def materialize_local(self, rel_path: str) -> Path:
        """Download remote file to local cache if missing or outdated, then return local Path."""
        norm = normalize_rel_path(rel_path)
        remote = self._remote_path(norm)
        ent = self._entry_index.get(norm)
        if ent is not None and not ent.is_dir and ent.size > 0:
            size, mtime = ent.size, ent.mtime
        else:
            st = self._sftp.stat(remote)
            size, mtime = int(st.st_size or 0), float(st.st_mtime or 0.0)

        key_src = f"{self.config.host}:{self.config.port}:{remote}:{size}:{mtime}"
        digest = hashlib.sha256(key_src.encode("utf-8")).hexdigest()[:16]
        suffix = posixpath.splitext(norm)[1]
        cached_path = self._cache_root / f"{digest}{suffix}"

        if not cached_path.exists():
            self._sftp.get(remote, str(cached_path))
        return cached_path

    def close(self) -> None:
        try:
            self._sftp.close()
        finally:
            self._client.close()
