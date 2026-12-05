"""SSH/SFTP DataSource with 1-RTT tree indexing, batch metadata streaming, and lazy video cache."""

from __future__ import annotations

import hashlib
import io
import logging
import posixpath
import shlex
import socket
import stat
import tarfile
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from eval_viewer.datasource.base import DataSource, FileEntry, normalize_rel_path

logger = logging.getLogger(__name__)

MAX_REMOTE_INDEX_ENTRIES = 100_000


@dataclass(frozen=True)
class SSHConfig:
    """Connection parameters for SSHDataSource."""

    host: str
    remote_root: str
    username: str = ""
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


def extract_tar_texts(raw_tar: bytes, encoding: str = "utf-8") -> dict[str, str]:
    """Unpack an in-memory uncompressed tar stream into {normalized_rel_path: text}."""
    results: dict[str, str] = {}
    if not raw_tar:
        return results
    with tarfile.open(fileobj=io.BytesIO(raw_tar), mode="r:") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            try:
                norm = normalize_rel_path(member.name)
            except ValueError:
                continue
            fobj = tf.extractfile(member)
            if fobj is None:
                continue
            results[norm] = fobj.read().decode(encoding, errors="replace")
    return results


def _resolve_ssh_config_entry(config: SSHConfig, paramiko_mod) -> dict:
    """Merge explicit SSHConfig fields with ~/.ssh/config if present."""
    hostname = config.host
    port = config.port
    username = config.username
    key_filename = config.key_filename
    sock = None

    ssh_config_path = Path("~/.ssh/config").expanduser()
    if ssh_config_path.is_file():
        try:
            parsed = paramiko_mod.SSHConfig.from_path(str(ssh_config_path))
            host_cfg = parsed.lookup(config.host)
            hostname = host_cfg.get("hostname", hostname)
            if port == 22 and "port" in host_cfg:
                try:
                    port = int(host_cfg["port"])
                except ValueError:
                    pass
            if not username and "user" in host_cfg:
                username = host_cfg["user"]
            if not key_filename and "identityfile" in host_cfg:
                ident = host_cfg["identityfile"]
                if isinstance(ident, list) and ident:
                    key_filename = ident[0]
                elif isinstance(ident, str):
                    key_filename = ident
            if "proxycommand" in host_cfg and host_cfg["proxycommand"]:
                sock = paramiko_mod.ProxyCommand(host_cfg["proxycommand"])
        except Exception:
            pass

    connect_kwargs: dict = {
        "hostname": hostname,
        "port": port,
        "timeout": config.timeout,
        "banner_timeout": config.timeout,
        "auth_timeout": config.timeout,
    }
    if username:
        connect_kwargs["username"] = username
    if key_filename:
        connect_kwargs["key_filename"] = str(Path(key_filename).expanduser())
    if config.password:
        connect_kwargs["password"] = config.password
    if sock is not None:
        connect_kwargs["sock"] = sock
    return connect_kwargs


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
        self._cache_root = (
            Path(cache_dir).expanduser().resolve()
            if cache_dir is not None
            else Path(tempfile.gettempdir()) / "eval_viewer_ssh_cache"
        )
        self._cache_root.mkdir(parents=True, exist_ok=True)

        client = paramiko.SSHClient()
        client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        connect_kwargs = _resolve_ssh_config_entry(config, paramiko)
        self._effective_user = str(connect_kwargs.get("username", config.username or ""))
        self._effective_host = str(connect_kwargs.get("hostname", config.host))
        self._effective_port = int(connect_kwargs.get("port", config.port))

        t0 = time.perf_counter()
        logger.info(
            "SSH connecting to %s:%s (user=%s)...",
            self._effective_host,
            self._effective_port,
            self._effective_user or "<default>",
        )
        client.connect(**connect_kwargs)
        self._client = client
        self._sftp = client.open_sftp()
        sftp_chan = self._sftp.get_channel()
        if sftp_chan is not None:
            sftp_chan.settimeout(config.timeout)
        logger.info("SSH & SFTP connected in %.2fs", time.perf_counter() - t0)

        # Expand leading '~' via SFTP home directory and validate target directory immediately
        raw_root = config.remote_root.strip()
        if raw_root == "~" or raw_root.startswith("~/"):
            remote_home = self._sftp.normalize(".")
            suffix = raw_root[2:] if raw_root.startswith("~/") else ""
            raw_root = posixpath.join(remote_home, suffix) if suffix else remote_home
        self._remote_root = raw_root.rstrip("/") or "/"

        try:
            root_stat = self._sftp.stat(self._remote_root)
        except OSError as exc:
            self.close()
            raise FileNotFoundError(f"Remote directory does not exist: {self._remote_root}") from exc
        if not stat.S_ISDIR(root_stat.st_mode or 0):
            self.close()
            raise NotADirectoryError(f"Remote path is not a directory: {self._remote_root}")
        logger.info("Remote root verified: %s", self._remote_root)

        self._indexed = False
        self._dir_index: dict[str, list[FileEntry]] = {}
        self._entry_index: dict[str, FileEntry] = {}
        self._build_remote_tree_index()

    def _exec_capture(
        self,
        cmd: str,
        stdin_bytes: bytes | None = None,
        max_bytes: int | None = None,
    ) -> tuple[int, bytes, bytes]:
        """Run a remote command safely without Paramiko stdout/stdin buffer deadlocks."""
        stdin, stdout, stderr = self._client.exec_command(cmd, timeout=self.config.timeout)
        chan = stdout.channel
        chan.settimeout(min(2.0, self.config.timeout))
        deadline = time.monotonic() + max(self.config.timeout, 20.0)

        writer_thread: threading.Thread | None = None
        if stdin_bytes is not None:
            def _write_stdin() -> None:
                try:
                    stdin.write(stdin_bytes)
                    stdin.flush()
                    stdin.channel.shutdown_write()
                except Exception:
                    pass

            writer_thread = threading.Thread(target=_write_stdin, daemon=True)
            writer_thread.start()
        else:
            stdin.close()

        err_chunks: list[bytes] = []

        def _read_stderr() -> None:
            try:
                err_chunks.append(stderr.read())
            except Exception:
                pass

        err_thread = threading.Thread(target=_read_stderr, daemon=True)
        err_thread.start()

        out_chunks: list[bytes] = []
        total_bytes = 0
        next_log_bytes = 256 * 1024
        t_start = time.monotonic()

        while True:
            if time.monotonic() > deadline:
                chan.close()
                raise TimeoutError(
                    f"リモートコマンドがタイムアウトしました ({time.monotonic() - t_start:.1f}s, "
                    f"受信済み {total_bytes // 1024} KB)。対象ディレクトリ配下のファイル/ディレクトリ数が多すぎます。"
                    "より下層のディレクトリを指定してください。"
                )
            try:
                chunk = stdout.read(65536)
            except socket.timeout:
                if chan.exit_status_ready() and not chan.recv_ready():
                    break
                continue
            if not chunk:
                break
            out_chunks.append(chunk)
            total_bytes += len(chunk)
            if total_bytes >= next_log_bytes:
                logger.info(
                    "SSH stream progress: %d KB received (%.1fs)",
                    total_bytes // 1024,
                    time.monotonic() - t_start,
                )
                next_log_bytes += 512 * 1024
            if max_bytes is not None and total_bytes > max_bytes:
                chan.close()
                raise RuntimeError(
                    f"リモート走査のデータ量が上限 ({max_bytes // (1024 * 1024)} MB) を超えました。"
                    "より下層のディレクトリ（例: 自分の実験フォルダ）を指定してください。"
                )

        err_thread.join(timeout=2.0)
        if writer_thread is not None:
            writer_thread.join(timeout=2.0)
        exit_code = chan.recv_exit_status()
        return exit_code, b"".join(out_chunks), b"".join(err_chunks)

    def _build_remote_tree_index(self) -> None:
        """Attempt 1-RTT directory indexing via GNU `find -prune -printf`; raise clearly on huge trees."""
        quoted_root = shlex.quote(self._remote_root)
        # Prune dot-dirs (.venv, .git, .cache) and Python/JS package trees so shared storage stays fast
        cmd = (
            f"find {quoted_root} -maxdepth 8 "
            f"\\( -name '.*' -o -name '__pycache__' -o -name 'node_modules' -o -name 'site-packages' \\) -prune "
            f"-o -mindepth 1 -printf '%y\\t%P\\t%s\\t%T@\\n'"
        )
        t0 = time.perf_counter()
        logger.info("Indexing remote tree via find: %s", self._remote_root)
        try:
            exit_code, raw_out, raw_err = self._exec_capture(cmd, max_bytes=20 * 1024 * 1024)
            elapsed = time.perf_counter() - t0
            if raw_out and exit_code in (0, 1):
                text = raw_out.decode("utf-8", errors="replace")
                line_count = text.count("\n")
                logger.info(
                    "Remote find completed in %.2fs (exit=%d, entries=%d, size=%d KB)",
                    elapsed,
                    exit_code,
                    line_count,
                    len(raw_out) // 1024,
                )
                if line_count > MAX_REMOTE_INDEX_ENTRIES:
                    raise RuntimeError(
                        f"対象ディレクトリ配下のエントリ数が多すぎます（{line_count:,}件 > 上限 {MAX_REMOTE_INDEX_ENTRIES:,}件）。"
                        "より下層の実験ディレクトリを指定してください。"
                    )
                self._dir_index, self._entry_index = parse_gnu_find_index(text)
                self._indexed = True
            else:
                err_preview = raw_err.decode("utf-8", errors="replace").strip()[:200]
                logger.warning(
                    "Remote find unusable (exit=%d, out=%dB, err=%r); falling back to SFTP listdir",
                    exit_code,
                    len(raw_out),
                    err_preview,
                )
        except (TimeoutError, RuntimeError):
            logger.error("Remote find aborted on %s after %.2fs", self._remote_root, time.perf_counter() - t0)
            self.close()
            raise
        except Exception as exc:
            logger.warning("Remote find failed (%s); falling back to SFTP listdir", exc)
            self._indexed = False

    @property
    def root_display(self) -> str:
        user_prefix = f"{self._effective_user}@" if self._effective_user else ""
        return f"ssh://{user_prefix}{self._effective_host}:{self._effective_port}{self._remote_root}"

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

    def read_texts_batch(self, rel_paths: list[str], encoding: str = "utf-8") -> dict[str, str]:
        """Fetch many small text files in 1 round-trip using remote `tar -C <root> -cf - -T -`."""
        unique_paths: list[str] = []
        seen: set[str] = set()
        for p in rel_paths:
            try:
                norm = normalize_rel_path(p)
            except ValueError:
                continue
            if norm and norm not in seen:
                seen.add(norm)
                unique_paths.append(norm)

        if not unique_paths:
            return {}

        if len(unique_paths) <= 3:
            return super().read_texts_batch(unique_paths, encoding=encoding)

        results: dict[str, str] = {}
        quoted_root = shlex.quote(self._remote_root)
        cmd = f"tar -C {quoted_root} -cf - -T -"
        stdin_payload = ("\n".join(unique_paths) + "\n").encode("utf-8")
        t0 = time.perf_counter()
        logger.info("Fetching %d metadata files via remote tar...", len(unique_paths))
        try:
            exit_code, raw_tar, _ = self._exec_capture(cmd, stdin_bytes=stdin_payload)
            if raw_tar and exit_code in (0, 1):
                results = extract_tar_texts(raw_tar, encoding=encoding)
                logger.info(
                    "Remote tar batch fetched %d/%d files in %.2fs",
                    len(results),
                    len(unique_paths),
                    time.perf_counter() - t0,
                )
        except Exception as exc:
            logger.warning("Remote tar batch failed (%s); falling back to SFTP", exc)
            results = {}

        # Fall back to SFTP for any paths not retrieved via tar
        missing = [p for p in unique_paths if p not in results]
        if missing and len(results) == 0:
            return super().read_texts_batch(missing, encoding=encoding)
        return results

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

        key_src = f"{self._effective_host}:{self._effective_port}:{remote}:{size}:{mtime}"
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
