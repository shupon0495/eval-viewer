"""Run discovery and multi-format parser (JSON, CSV, TXT/LOG, videos) for robosuite & LIBERO."""

from __future__ import annotations

import csv
import io
import json
import logging
import posixpath
import re
import threading
import time
from pathlib import PurePosixPath
from typing import Any

logger = logging.getLogger(__name__)

from eval_viewer.datasource.base import DataSource
from eval_viewer.models import BenchmarkType, EpisodeRecord, EvalRun, TaskSummary
from eval_viewer.parsers.base import (
    ARCHIVE_EXTENSIONS,
    METRIC_EXTENSIONS,
    VIDEO_EXTENSIONS,
    detect_benchmark,
    detect_libero_suite,
    normalize_rate,
    parse_bool,
    parse_float,
    parse_int,
    parse_video_filename,
)
from eval_viewer.parsers.capx import (
    collect_capx_metadata_paths,
    is_capx_task_dir,
    merge_capx_runs,
    parse_capx_task_dir,
)

CONTAINER_DIR_NAMES = {"libero", "robosuite", "eval", "evals", "results", "runs", "benchmarks", "outputs"}
MEDIA_SUBDIR_NAMES = {"videos", "rollouts", "media", "recordings"}
IGNORED_DIR_NAMES = {"aaa_done_flag", "prompts_and_responses", "turn_timings", "__pycache__"}
EPISODE_HINT_KEYS = {
    "task",
    "task_name",
    "env",
    "env_name",
    "episode",
    "episode_id",
    "ep",
    "rollout_id",
    "success",
    "is_success",
    "solved",
    "passed",
    "succeeded",
    "reward",
    "return",
    "episode_return",
    "video",
    "video_path",
}


def _ext(name: str) -> str:
    return PurePosixPath(name).suffix.lower()


def _join_rel(base: str, child: str) -> str:
    if not base:
        return child
    return f"{base}/{child}"


def _pick(d: dict[str, Any], keys: tuple[str, ...]) -> Any:
    lower_map = {str(k).lower(): v for k, v in d.items()}
    for k in keys:
        if k in lower_map and lower_map[k] not in ("", None):
            return lower_map[k]
    return None


def _normalize_ep_id(raw: Any, fallback_idx: int) -> str:
    if raw is None or str(raw).strip() == "":
        return f"ep_{fallback_idx:03d}"
    s = str(raw).strip()
    if s.isdigit():
        return f"ep_{int(s):03d}"
    return s


def _resolve_video_path(
    raw_video: str | None,
    run_root: str,
    source_file: str,
    all_videos: list[str],
    video_by_name: dict[str, str],
) -> str | None:
    if not raw_video:
        return None
    cleaned = str(raw_video).replace("\\", "/").strip()
    if not cleaned:
        return None

    # 1. Exact match in run videos
    if cleaned in all_videos:
        return cleaned

    # 2. Relative to run root
    cand_run = posixpath.normpath(_join_rel(run_root, cleaned))
    if cand_run in all_videos:
        return cand_run

    # 3. Relative to source_file's parent directory
    src_dir = posixpath.dirname(source_file)
    cand_src = posixpath.normpath(_join_rel(src_dir, cleaned))
    if cand_src in all_videos:
        return cand_src

    # 4. Basename fallback
    base = posixpath.basename(cleaned)
    if base in video_by_name:
        return video_by_name[base]

    return None


def _parse_episode_dict(
    item: dict[str, Any],
    run_id: str,
    run_root: str,
    default_benchmark: BenchmarkType,
    default_suite: str,
    source_file: str,
    idx: int,
    all_videos: list[str],
    video_by_name: dict[str, str],
) -> EpisodeRecord:
    task = str(
        _pick(item, ("task", "task_name", "env", "env_name", "task_description")) or "default_task"
    )
    ep_id = _normalize_ep_id(_pick(item, ("episode_id", "episode", "ep", "rollout_id", "id")), idx)
    success = parse_bool(_pick(item, ("success", "is_success", "solved", "passed", "succeeded")))
    reward = parse_float(_pick(item, ("reward", "return", "episode_return", "total_reward", "score")))
    steps = parse_int(_pick(item, ("steps", "length", "num_steps", "episode_length", "horizon")))
    instruction = _pick(item, ("instruction", "language_instruction", "prompt", "task_description"))
    suite = str(_pick(item, ("suite", "task_suite", "task_suite_name")) or default_suite or detect_libero_suite(task))
    raw_video = _pick(item, ("video_path", "video", "mp4", "gif", "media_path", "rollout_video"))
    video_path = _resolve_video_path(raw_video, run_root, source_file, all_videos, video_by_name)
    bench = detect_benchmark(
        f"{run_root} {suite} {task}",
        explicit=str(_pick(item, ("benchmark",)) or "") or (
            default_benchmark.value if default_benchmark != BenchmarkType.UNKNOWN else None
        ),
        task_names=[task],
    )
    return EpisodeRecord(
        run_id=run_id,
        benchmark=bench,
        task=task,
        episode_id=ep_id,
        suite=suite,
        success=success,
        reward=reward,
        steps=steps,
        video_path=video_path,
        source_file=source_file,
        instruction=str(instruction) if instruction is not None else None,
        metadata={k: v for k, v in item.items() if k not in ("video", "video_path")},
    )


def _looks_like_episode_dict(item: dict[str, Any]) -> bool:
    lower_keys = {str(k).lower() for k in item.keys()}
    return bool(lower_keys & EPISODE_HINT_KEYS)


def _parse_json_file(
    ds: DataSource,
    rel_path: str,
    run: EvalRun,
    all_videos: list[str],
    video_by_name: dict[str, str],
) -> None:
    try:
        data = json.loads(ds.read_text(rel_path))
    except (json.JSONDecodeError, OSError):
        return

    if isinstance(data, list):
        dict_items = [item for item in data if isinstance(item, dict) and _looks_like_episode_dict(item)]
        for idx, item in enumerate(dict_items, start=1):
            run.episodes.append(
                _parse_episode_dict(
                    item, run.run_id, run.root_path, run.benchmark, run.suite,
                    rel_path, idx, all_videos, video_by_name,
                )
            )
        return

    if not isinstance(data, dict):
        return

    # Extract run-level metadata if present
    for key in ("model_name", "model", "policy"):
        if key in data and data[key] and not run.model_name:
            run.model_name = str(data[key])
    for key in ("checkpoint", "ckpt", "step"):
        if key in data and data[key] and not run.checkpoint:
            run.checkpoint = str(data[key])
    for key in ("suite", "task_suite", "task_suite_name"):
        if key in data and data[key] and not run.suite:
            run.suite = str(data[key])
    if "benchmark" in data and data["benchmark"]:
        run.benchmark = detect_benchmark(run.root_path, explicit=str(data["benchmark"]))

    # Case 1: episodes / rollouts / results list
    for list_key in ("episodes", "rollouts", "results", "trials"):
        val = data.get(list_key)
        if isinstance(val, list):
            for idx, item in enumerate(val, start=1):
                if isinstance(item, dict):
                    run.episodes.append(
                        _parse_episode_dict(
                            item, run.run_id, run.root_path, run.benchmark, run.suite,
                            rel_path, idx, all_videos, video_by_name,
                        )
                    )
            return

    # Case 2: tasks mapping ({"tasks": {task_name: ...}})
    tasks_obj = data.get("tasks") or data.get("per_task") or data.get("task_results")
    if isinstance(tasks_obj, dict):
        _parse_task_mapping(tasks_obj, run, rel_path, all_videos, video_by_name)
        return

    # Case 3: single summary dict with success_rate
    sr_val = _pick(data, ("success_rate", "sr", "avg_success", "mean_success_rate"))
    if sr_val is not None:
        task_name = str(_pick(data, ("task", "task_name", "env", "env_name")) or run.name)
        num_eps = parse_int(_pick(data, ("num_episodes", "episodes", "total_episodes", "n_episodes"))) or 0
        sr = normalize_rate(parse_float(sr_val))
        num_succ = parse_int(_pick(data, ("num_successes", "successes")))
        if num_succ is None and sr is not None and num_eps > 0:
            num_succ = round(sr * num_eps)
        run.task_summaries.append(
            TaskSummary(
                run_id=run.run_id,
                benchmark=run.benchmark,
                task=task_name,
                suite=run.suite,
                num_episodes=num_eps,
                num_successes=num_succ or 0,
                success_rate=sr,
                avg_reward=parse_float(_pick(data, ("avg_reward", "mean_reward", "avg_return", "return"))),
                avg_steps=parse_float(_pick(data, ("avg_steps", "mean_steps", "avg_length"))),
                source_file=rel_path,
            )
        )
        return

    # Case 4: top-level dict mapping task_name -> float or stats dict
    if data and all(isinstance(v, (int, float, dict)) for v in data.values()):
        _parse_task_mapping(data, run, rel_path, all_videos, video_by_name)


def _parse_task_mapping(
    mapping: dict[str, Any],
    run: EvalRun,
    rel_path: str,
    all_videos: list[str],
    video_by_name: dict[str, str],
) -> None:
    skip_keys = {"overall", "mean", "average", "total", "summary", "meta", "metadata", "config"}
    for task_name, val in mapping.items():
        if str(task_name).lower() in skip_keys:
            continue
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            run.task_summaries.append(
                TaskSummary(
                    run_id=run.run_id,
                    benchmark=run.benchmark,
                    task=str(task_name),
                    suite=run.suite,
                    success_rate=normalize_rate(float(val)),
                    source_file=rel_path,
                )
            )
        elif isinstance(val, list):
            for idx, item in enumerate(val, start=1):
                if isinstance(item, dict):
                    merged = {"task": task_name, **item}
                    run.episodes.append(
                        _parse_episode_dict(
                            merged, run.run_id, run.root_path, run.benchmark, run.suite,
                            rel_path, idx, all_videos, video_by_name,
                        )
                    )
        elif isinstance(val, dict):
            sr = normalize_rate(parse_float(_pick(val, ("success_rate", "sr", "avg_success"))))
            num_eps = parse_int(_pick(val, ("num_episodes", "episodes", "total_episodes", "count"))) or 0
            num_succ = parse_int(_pick(val, ("num_successes", "successes")))
            if num_succ is None and sr is not None and num_eps > 0:
                num_succ = round(sr * num_eps)
            if sr is not None or num_eps > 0:
                run.task_summaries.append(
                    TaskSummary(
                        run_id=run.run_id,
                        benchmark=run.benchmark,
                        task=str(task_name),
                        suite=run.suite,
                        num_episodes=num_eps,
                        num_successes=num_succ or 0,
                        success_rate=sr,
                        avg_reward=parse_float(_pick(val, ("avg_reward", "mean_reward", "avg_return", "reward"))),
                        avg_steps=parse_float(_pick(val, ("avg_steps", "mean_steps", "avg_length", "steps"))),
                        source_file=rel_path,
                    )
                )


def _parse_csv_file(
    ds: DataSource,
    rel_path: str,
    run: EvalRun,
    all_videos: list[str],
    video_by_name: dict[str, str],
) -> None:
    try:
        text = ds.read_text(rel_path)
    except OSError:
        return

    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        return

    fields_lower = {f.strip().lower() for f in reader.fieldnames if f}
    is_summary_csv = "success_rate" in fields_lower and "success" not in fields_lower and "is_success" not in fields_lower

    for idx, row in enumerate(reader, start=1):
        clean_row = {k.strip(): v for k, v in row.items() if k is not None}
        if is_summary_csv:
            task = str(_pick(clean_row, ("task", "task_name", "env", "env_name")) or f"task_{idx}")
            sr = normalize_rate(parse_float(_pick(clean_row, ("success_rate", "sr"))))
            num_eps = parse_int(_pick(clean_row, ("num_episodes", "episodes", "count"))) or 0
            num_succ = parse_int(_pick(clean_row, ("num_successes", "successes")))
            if num_succ is None and sr is not None and num_eps > 0:
                num_succ = round(sr * num_eps)
            run.task_summaries.append(
                TaskSummary(
                    run_id=run.run_id,
                    benchmark=run.benchmark,
                    task=task,
                    suite=str(_pick(clean_row, ("suite", "task_suite")) or run.suite),
                    num_episodes=num_eps,
                    num_successes=num_succ or 0,
                    success_rate=sr,
                    avg_reward=parse_float(_pick(clean_row, ("avg_reward", "mean_reward", "reward"))),
                    avg_steps=parse_float(_pick(clean_row, ("avg_steps", "mean_steps", "steps"))),
                    source_file=rel_path,
                )
            )
        else:
            run.episodes.append(
                _parse_episode_dict(
                    clean_row, run.run_id, run.root_path, run.benchmark, run.suite,
                    rel_path, idx, all_videos, video_by_name,
                )
            )


def _parse_text_log(ds: DataSource, rel_path: str, run: EvalRun) -> None:
    try:
        text = ds.read_text(rel_path)
    except OSError:
        return

    current_task = run.name
    ep_counter = 0

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue

        # Task header line: "Task: Lift" or "Task description: ..."
        m_task = re.match(r"^task(?:\s+name|\s+description)?\s*[:=]\s*(.+)$", line, re.IGNORECASE)
        if m_task and "success" not in line.lower():
            current_task = m_task.group(1).strip()
            continue

        # Episode line: "Episode 1 | success=True | reward=0.95 | steps=120"
        m_ep = re.search(r"(?:episode|ep|rollout)\s*[#:=_-]?\s*(\d+)", line, re.IGNORECASE)
        m_succ = re.search(r"success\s*[:=]\s*(true|false|1|0|yes|no)", line, re.IGNORECASE)
        if m_ep and m_succ:
            ep_counter += 1
            ep_num = int(m_ep.group(1))
            m_inline_task = re.search(r"task\s*[:=]\s*([^|,]+)", line, re.IGNORECASE)
            task = m_inline_task.group(1).strip() if m_inline_task else current_task
            m_rew = re.search(r"(?:reward|return)\s*[:=]\s*([-+]?\d*\.?\d+)", line, re.IGNORECASE)
            m_steps = re.search(r"(?:steps|length)\s*[:=]\s*(\d+)", line, re.IGNORECASE)
            run.episodes.append(
                EpisodeRecord(
                    run_id=run.run_id,
                    benchmark=run.benchmark,
                    task=task,
                    episode_id=f"ep_{ep_num:03d}",
                    suite=run.suite,
                    success=parse_bool(m_succ.group(1)),
                    reward=parse_float(m_rew.group(1)) if m_rew else None,
                    steps=parse_int(m_steps.group(1)) if m_steps else None,
                    source_file=rel_path,
                )
            )
            continue

        # Summary line: "Lift: 8/10 (80.0%)" or "Task Lift success rate: 0.85"
        m_frac = re.match(
            r"^([A-Za-z0-9_\- ]+?)\s*[:|]\s*(\d+)\s*/\s*(\d+)(?:\s*\(([\d.]+)%\))?",
            line,
        )
        if m_frac:
            task = m_frac.group(1).strip()
            n_succ = int(m_frac.group(2))
            n_eps = int(m_frac.group(3))
            if n_eps > 0:
                run.task_summaries.append(
                    TaskSummary(
                        run_id=run.run_id,
                        benchmark=run.benchmark,
                        task=task,
                        suite=run.suite,
                        num_episodes=n_eps,
                        num_successes=n_succ,
                        success_rate=n_succ / n_eps,
                        source_file=rel_path,
                    )
                )


def _link_and_supplement_videos(run: EvalRun, all_videos: list[str]) -> None:
    """Attach unmatched video files to existing episodes, or create episode records from videos."""
    used_videos = {ep.video_path for ep in run.episodes if ep.video_path}
    remaining = [v for v in all_videos if v not in used_videos]
    if not remaining:
        return

    # Try matching remaining videos to episodes without video_path by (task, episode_id)
    parsed_cache = {v: parse_video_filename(v, run_root=run.root_path) for v in remaining}
    matched_videos: set[str] = set()

    for ep in run.episodes:
        if ep.video_path:
            continue
        ep_task_norm = ep.task.lower().replace(" ", "_")
        for v in remaining:
            if v in matched_videos:
                continue
            info = parsed_cache[v]
            v_task_norm = str(info["task"]).lower().replace(" ", "_")
            if info["episode_id"] == ep.episode_id and (
                v_task_norm == ep_task_norm or ep_task_norm in v.lower()
            ):
                ep.video_path = v
                matched_videos.add(v)
                break

    # Fallback 2: attach remaining videos to video-less episodes of the same task in order
    for ep in run.episodes:
        if ep.video_path:
            continue
        ep_task_norm = ep.task.lower().replace(" ", "_")
        for v in remaining:
            if v in matched_videos:
                continue
            info = parsed_cache[v]
            v_task_norm = str(info["task"]).lower().replace(" ", "_")
            if v_task_norm == ep_task_norm or ep_task_norm in v.lower():
                ep.video_path = v
                matched_videos.add(v)
                break

    # Fallback 3: expose any still-unmatched video files as EpisodeRecords so every video is previewable
    for v in remaining:
        if v in matched_videos:
            continue
        info = parsed_cache[v]
        task = str(info["task"])
        suite = str(info["suite"]) or run.suite
        bench = detect_benchmark(
            f"{run.root_path} {suite} {task}",
            explicit=run.benchmark.value if run.benchmark != BenchmarkType.UNKNOWN else None,
            task_names=[task],
        )
        run.episodes.append(
            EpisodeRecord(
                run_id=run.run_id,
                benchmark=bench,
                task=task,
                episode_id=str(info["episode_id"]),
                suite=suite,
                success=info["success"] if isinstance(info["success"], bool) else None,
                video_path=v,
                source_file=v,
            )
        )


def _dir_looks_like_run_or_branch(ds: DataSource, rel_dir: str) -> bool:
    """Return True if rel_dir directly holds CaP-X trials, metrics, media subdirs, or further subdirs."""
    entries = ds.list_dir(rel_dir)
    if is_capx_task_dir(entries):
        return True
    if any(not e.is_dir and e.suffix in METRIC_EXTENSIONS for e in entries):
        return True
    if any(e.is_dir and e.name.lower() in MEDIA_SUBDIR_NAMES for e in entries):
        return True
    if any(
        e.is_dir and e.name.lower() not in MEDIA_SUBDIR_NAMES | IGNORED_DIR_NAMES for e in entries
    ):
        return True
    return False


def _check_cancelled(cancel_event: threading.Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("ユーザーにより読み込みが停止されました。")


def _find_roots_and_capx_dirs(
    ds: DataSource,
    max_depth: int = 8,
    cancel_event: threading.Event | None = None,
) -> tuple[list[str], list[str]]:
    """Recursively locate standard evaluation run roots and CaP-X task directories."""
    run_roots: list[str] = []
    capx_dirs: list[str] = []

    def _recurse(rel_dir: str, depth: int) -> None:
        _check_cancelled(cancel_event)
        entries = ds.list_dir(rel_dir)
        if is_capx_task_dir(entries):
            capx_dirs.append(rel_dir)
            return

        files = [e for e in entries if not e.is_dir]
        dirs = [e for e in entries if e.is_dir and e.name.lower() not in IGNORED_DIR_NAMES]

        has_direct_metrics = any(e.suffix in METRIC_EXTENSIONS for e in files)
        has_direct_videos = any(e.suffix in VIDEO_EXTENSIONS for e in files)
        has_media_subdir = any(d.name.lower() in MEDIA_SUBDIR_NAMES for d in dirs)
        non_media_dirs = [d for d in dirs if d.name.lower() not in MEDIA_SUBDIR_NAMES]

        children_look_like_runs = False
        if non_media_dirs and not has_direct_videos and not has_media_subdir and depth < max_depth:
            if not has_direct_metrics:
                children_look_like_runs = True
            else:
                children_look_like_runs = any(
                    _dir_looks_like_run_or_branch(ds, d.path) for d in non_media_dirs
                )

        if (has_direct_metrics or has_direct_videos or has_media_subdir) and not children_look_like_runs:
            run_roots.append(rel_dir)
            return

        if depth >= max_depth:
            if files or dirs:
                run_roots.append(rel_dir)
            return

        before_count = len(run_roots) + len(capx_dirs)
        for d in non_media_dirs:
            _recurse(d.path, depth + 1)

        if (
            len(run_roots) + len(capx_dirs) == before_count
            and (has_direct_metrics or has_direct_videos or has_media_subdir)
        ):
            run_roots.append(rel_dir)

    _recurse("", 0)
    return run_roots, capx_dirs


def find_unextracted_archives(ds: DataSource) -> list[str]:
    """Detect unextracted archive files (.tar.zst, .zip, etc.) in the top two directory levels."""
    archives: list[str] = []
    try:
        top = ds.list_dir("")
    except OSError:
        return archives

    for e in top:
        if not e.is_dir and e.suffix in ARCHIVE_EXTENSIONS:
            archives.append(e.path)
        elif e.is_dir and e.name.lower() not in IGNORED_DIR_NAMES:
            try:
                for sub in ds.list_dir(e.path):
                    if not sub.is_dir and sub.suffix in ARCHIVE_EXTENSIONS:
                        archives.append(sub.path)
            except OSError:
                continue
    return sorted(archives)


def _load_single_run(ds: DataSource, run_root: str) -> EvalRun | None:
    metric_files: list[str] = []
    video_files: list[str] = []

    for entry in ds.walk(run_root):
        if entry.is_dir:
            continue
        ext = entry.suffix
        if ext in METRIC_EXTENSIONS:
            metric_files.append(entry.path)
        elif ext in VIDEO_EXTENSIONS:
            video_files.append(entry.path)

    if not metric_files and not video_files:
        return None

    run_id = run_root if run_root else PurePosixPath(ds.root_display).name or "root"
    name = PurePosixPath(run_id).name
    initial_suite = detect_libero_suite(run_id)
    initial_bench = detect_benchmark(run_id)

    run = EvalRun(
        run_id=run_id,
        name=name,
        root_path=run_root,
        benchmark=initial_bench,
        suite=initial_suite,
        raw_files=sorted(metric_files),
    )

    video_by_name = {posixpath.basename(v): v for v in video_files}

    # Parse JSON first (richest metadata), then CSV, then TXT/LOG
    for mf in sorted(metric_files):
        ext = _ext(mf)
        if ext == ".json":
            _parse_json_file(ds, mf, run, video_files, video_by_name)
    for mf in sorted(metric_files):
        if _ext(mf) == ".csv":
            _parse_csv_file(ds, mf, run, video_files, video_by_name)
    for mf in sorted(metric_files):
        if _ext(mf) in (".txt", ".log"):
            _parse_text_log(ds, mf, run)

    _link_and_supplement_videos(run, video_files)

    # Finalize benchmark & suite inference using discovered task names
    all_tasks = [ep.task for ep in run.episodes] + [ts.task for ts in run.task_summaries]
    if run.benchmark == BenchmarkType.UNKNOWN:
        run.benchmark = detect_benchmark(run.root_path, task_names=all_tasks)
    if not run.suite:
        run.suite = detect_libero_suite(" ".join([run.root_path, *all_tasks]))

    # Propagate resolved run benchmark/suite to records with UNKNOWN
    for ep in run.episodes:
        if ep.benchmark == BenchmarkType.UNKNOWN:
            ep.benchmark = run.benchmark
        if not ep.suite and run.suite:
            ep.suite = run.suite
    for ts in run.task_summaries:
        if ts.benchmark == BenchmarkType.UNKNOWN:
            ts.benchmark = run.benchmark
        if not ts.suite and run.suite:
            ts.suite = run.suite

    return run


def discover_runs(
    ds: DataSource,
    cancel_event: threading.Event | None = None,
) -> list[EvalRun]:
    """Scan a DataSource and parse all discovered robosuite & LIBERO evaluation runs."""
    t0 = time.perf_counter()
    run_roots, capx_dirs = _find_roots_and_capx_dirs(ds, cancel_event=cancel_event)
    logger.info(
        "Discovered %d standard run roots and %d CaP-X task dirs in %.2fs",
        len(run_roots),
        len(capx_dirs),
        time.perf_counter() - t0,
    )
    runs: list[EvalRun] = []

    if capx_dirs:
        _check_cancelled(cancel_event)
        meta_paths = collect_capx_metadata_paths(ds, capx_dirs)
        _check_cancelled(cancel_event)
        preloaded_texts = ds.read_texts_batch(meta_paths) if meta_paths else {}
        parsed_units = []
        for c_dir in capx_dirs:
            _check_cancelled(cancel_event)
            model_name, bench, suite, episodes, raw_files = parse_capx_task_dir(
                ds, c_dir, preloaded_texts=preloaded_texts
            )
            if episodes or raw_files:
                parsed_units.append((c_dir, model_name, bench, suite, episodes, raw_files))
        runs.extend(merge_capx_runs(parsed_units))

    for run_root in run_roots:
        _check_cancelled(cancel_event)
        run = _load_single_run(ds, run_root)
        if run is not None:
            runs.append(run)

    return runs
