"""Parser for CaP-X / GENIAC Prize evaluation directories (LIBERO & robosuite).

Supports segmented multi-part layouts such as:
  <part>/seg_<task>_<seed>/outputs/<model>/<task>/
    ├── summaries.txt
    ├── turn_timings/trial_<seed>.json
    └── trial_<seed>_sandboxrc_<rc>_reward_<r>_taskcompleted_<0|1>/
        ├── video_combined.mp4
        ├── video_turn_00.mp4
        ├── visual_feedback_00.png
        ├── code.py
        └── summary.txt
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any

from eval_viewer.datasource.base import DataSource, FileEntry
from eval_viewer.models import BenchmarkType, EpisodeRecord, EvalRun
from eval_viewer.parsers.detection import (
    IMAGE_EXTENSIONS,
    TEXT_VIEWABLE_EXTENSIONS,
    VIDEO_EXTENSIONS,
    detect_benchmark,
    detect_libero_suite,
    parse_bool,
    parse_float,
    parse_int,
)

TRIAL_DIR_RE = re.compile(
    r"^trial_(\d+)"
    r"(?:_sandboxrc_(-?\d+))?"
    r"(?:_reward_([-+]?\d*\.?\d+))?"
    r"(?:_taskcompleted_(\d+))?$",
    re.IGNORECASE,
)
TRIAL_TIMING_RE = re.compile(r"^trial_(\d+)\.json$", re.IGNORECASE)


def is_capx_task_dir(entries: list[FileEntry]) -> bool:
    """Return True if directory entries match a CaP-X task output directory."""
    for e in entries:
        if e.is_dir and (TRIAL_DIR_RE.match(e.name) or e.name == "turn_timings"):
            return True
    return False


@dataclass
class _TrialDirCandidate:
    entry: FileEntry
    trial_num: int
    sandbox_rc: int | None
    reward: float | None
    task_completed: int | None


def _parse_summaries_model(
    ds: DataSource,
    summaries_path: str,
    preloaded_texts: dict[str, str] | None = None,
) -> str:
    if preloaded_texts is not None and summaries_path in preloaded_texts:
        text = preloaded_texts[summaries_path]
    else:
        try:
            text = ds.read_text(summaries_path)
        except OSError:
            return ""
    for line in text.splitlines():
        if line.lower().startswith("model:"):
            return line.split(":", 1)[1].strip()
    return ""


def _parse_trial_summary_txt(ds: DataSource, summary_path: str) -> dict[str, Any]:
    """Fallback parser for per-trial summary.txt when turn_timings JSON is absent."""
    result: dict[str, Any] = {}
    try:
        text = ds.read_text(summary_path)
    except OSError:
        return result

    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("# Goal:") and "instruction" not in result:
            result["instruction"] = stripped.removeprefix("# Goal:").strip()
        elif stripped.lower().startswith("reward:"):
            result["reward"] = parse_float(stripped.split(":", 1)[1].strip())
        elif stripped.lower().startswith("task completed:"):
            result["success"] = parse_bool(stripped.split(":", 1)[1].strip())
        elif stripped.lower().startswith("num regenerations:"):
            result["regenerations"] = parse_int(stripped.split(":", 1)[1].strip())
    return result


def _select_canonical_trial_dir(
    ds: DataSource,
    candidates: list[_TrialDirCandidate],
    expected_success: bool | None,
) -> tuple[_TrialDirCandidate, list[FileEntry]]:
    """Pick the final attempt folder when multiple trial_<seed>_* folders exist."""
    best_cand = candidates[0]
    best_children: list[FileEntry] = []
    best_score = (-1, -1, -1, -1)

    for cand in candidates:
        try:
            children = ds.list_dir(cand.entry.path)
        except OSError:
            children = []
        names = {c.name for c in children if not c.is_dir}
        has_combined = 1 if "video_combined.mp4" in names else 0
        has_any_video = 1 if any(c.suffix in VIDEO_EXTENSIONS for c in children if not c.is_dir) else 0
        matches_timing = 0
        if expected_success is not None and cand.task_completed is not None:
            matches_timing = 1 if bool(cand.task_completed) == expected_success else 0
        completed_flag = 1 if cand.task_completed == 1 else 0
        score = (
            has_combined * 2 + has_any_video,
            matches_timing,
            len(names),
            completed_flag,
        )
        if score > best_score:
            best_score = score
            best_cand = cand
            best_children = children

    return best_cand, best_children


def collect_capx_metadata_paths(ds: DataSource, task_dirs: list[str]) -> list[str]:
    """Collect all summaries.txt and turn_timings/trial_*.json paths for 1-RTT batch prefetching."""
    paths: list[str] = []
    for task_dir in task_dirs:
        try:
            entries = ds.list_dir(task_dir)
        except OSError:
            continue
        for e in entries:
            if not e.is_dir and e.name == "summaries.txt":
                paths.append(e.path)
            elif e.is_dir and e.name == "turn_timings":
                try:
                    for te in ds.list_dir(e.path):
                        if not te.is_dir and TRIAL_TIMING_RE.match(te.name):
                            paths.append(te.path)
                except OSError:
                    continue
    return paths


def parse_capx_task_dir(
    ds: DataSource,
    task_dir: str,
    preloaded_texts: dict[str, str] | None = None,
) -> tuple[str, BenchmarkType, str, list[EpisodeRecord], list[str]]:
    """Parse one CaP-X task output directory.

    Returns (model_name, benchmark, suite, episodes, raw_files).
    """
    entries = ds.list_dir(task_dir)
    p = PurePosixPath(task_dir) if task_dir else PurePosixPath(ds.root_display)
    task_name = p.name or "task"
    fallback_model = p.parent.name if task_dir and p.parent.name not in ("", ".", "outputs") else ""

    raw_files: list[str] = []
    summaries_model = ""
    for e in entries:
        if not e.is_dir and e.name in ("summaries.txt", "initial_prompt.txt"):
            raw_files.append(e.path)
            if e.name == "summaries.txt":
                summaries_model = _parse_summaries_model(ds, e.path, preloaded_texts=preloaded_texts)

    # 1. Load turn_timings/trial_<seed>.json if present
    timings_by_trial: dict[int, dict[str, Any]] = {}
    timings_model = ""
    if any(e.is_dir and e.name == "turn_timings" for e in entries):
        t_dir = f"{task_dir}/turn_timings" if task_dir else "turn_timings"
        for te in ds.list_dir(t_dir):
            if te.is_dir:
                continue
            m = TRIAL_TIMING_RE.match(te.name)
            if not m:
                continue
            trial_num = int(m.group(1))
            try:
                raw_text = (
                    preloaded_texts[te.path]
                    if (preloaded_texts is not None and te.path in preloaded_texts)
                    else ds.read_text(te.path)
                )
                payload = json.loads(raw_text)
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(payload, dict):
                timings_by_trial[trial_num] = payload
                if not timings_model:
                    cfg = payload.get("config")
                    if isinstance(cfg, dict) and cfg.get("model"):
                        timings_model = str(cfg["model"])

    model_name = summaries_model or timings_model or fallback_model or "unknown_model"
    suite = detect_libero_suite(f"{task_dir} {task_name}")
    benchmark = detect_benchmark(f"{task_dir} {suite} {task_name}", task_names=[task_name])

    # 2. Group trial_<seed>_* directories by trial seed number
    candidates_by_trial: dict[int, list[_TrialDirCandidate]] = {}
    for e in entries:
        if not e.is_dir:
            continue
        m = TRIAL_DIR_RE.match(e.name)
        if not m:
            continue
        t_num = int(m.group(1))
        cand = _TrialDirCandidate(
            entry=e,
            trial_num=t_num,
            sandbox_rc=parse_int(m.group(2)),
            reward=parse_float(m.group(3)),
            task_completed=parse_int(m.group(4)),
        )
        candidates_by_trial.setdefault(t_num, []).append(cand)

    all_trial_nums = sorted(set(timings_by_trial.keys()) | set(candidates_by_trial.keys()))
    episodes: list[EpisodeRecord] = []

    for t_num in all_trial_nums:
        t_json = timings_by_trial.get(t_num)
        cands = candidates_by_trial.get(t_num, [])

        timing_reward = parse_float(t_json.get("reward")) if t_json else None
        expected_task_succ: bool | None = None
        if t_json and "task_completed" in t_json:
            expected_task_succ = parse_bool(t_json.get("task_completed"))
        elif timing_reward is not None:
            expected_task_succ = timing_reward >= 1.0

        chosen_cand: _TrialDirCandidate | None = None
        child_entries: list[FileEntry] = []
        if cands:
            chosen_cand, child_entries = _select_canonical_trial_dir(ds, cands, expected_task_succ)

        # Collect media, code, summary, and extra viewable text/JSON files inside the canonical trial dir
        turn_videos: list[str] = []
        combined_video: str | None = None
        feedback_images: list[str] = []
        code_path: str | None = None
        summary_path: str | None = None
        extra_files: list[str] = []

        for ce in child_entries:
            if ce.is_dir:
                continue
            if ce.name == "video_combined.mp4":
                combined_video = ce.path
            elif ce.suffix in VIDEO_EXTENSIONS:
                turn_videos.append(ce.path)
            elif ce.suffix in IMAGE_EXTENSIONS:
                feedback_images.append(ce.path)
            elif ce.name == "code.py":
                code_path = ce.path
            elif ce.name == "summary.txt":
                summary_path = ce.path
            elif ce.suffix in TEXT_VIEWABLE_EXTENSIONS:
                extra_files.append(ce.path)

        ordered_videos = ([combined_video] if combined_video else []) + sorted(turn_videos)
        main_video = ordered_videos[0] if ordered_videos else None
        if summary_path:
            raw_files.append(summary_path)

        # Resolve task completion (note: turn_timings["success"] in CaP-X is code_gen_success, NOT task_completed!)
        success: bool | None = None
        if chosen_cand is not None and chosen_cand.task_completed is not None:
            success = bool(chosen_cand.task_completed)
        elif t_json and "task_completed" in t_json:
            success = parse_bool(t_json.get("task_completed"))

        reward = timing_reward
        if reward is None and chosen_cand is not None and chosen_cand.reward is not None:
            reward = chosen_cand.reward

        duration_s = parse_float(t_json.get("trial_s")) if t_json else None
        regenerations = parse_int(t_json.get("num_regenerations")) if t_json else None
        steps: int | None = None
        if t_json and isinstance(t_json.get("turns"), list):
            total_frames = sum(
                parse_int(turn.get("frames")) or 0
                for turn in t_json["turns"]
                if isinstance(turn, dict)
            )
            steps = total_frames if total_frames > 0 else None

        instruction: str | None = None
        if (success is None or reward is None) and summary_path:
            parsed_txt = _parse_trial_summary_txt(ds, summary_path)
            if success is None:
                success = parsed_txt.get("success")
            if reward is None:
                reward = parsed_txt.get("reward")
            if regenerations is None:
                regenerations = parsed_txt.get("regenerations")
            instruction = parsed_txt.get("instruction")

        if success is None and reward is not None:
            success = reward >= 1.0

        meta: dict[str, Any] = {"seed": t_num}
        if t_json and "success" in t_json:
            meta["code_gen_success"] = parse_bool(t_json.get("success"))
        if duration_s is not None:
            meta["trial_s"] = round(duration_s, 2)
        if regenerations is not None:
            meta["num_regenerations"] = regenerations
        if t_json and "num_code_blocks" in t_json:
            meta["num_code_blocks"] = t_json["num_code_blocks"]
        if chosen_cand and chosen_cand.sandbox_rc is not None:
            meta["sandbox_rc"] = chosen_cand.sandbox_rc

        source_file = (
            f"{task_dir}/turn_timings/trial_{t_num}.json"
            if (t_json and task_dir)
            else (f"turn_timings/trial_{t_num}.json" if t_json else (summary_path or main_video))
        )

        episodes.append(
            EpisodeRecord(
                run_id="",  # Populated when merged into EvalRun
                benchmark=benchmark,
                task=task_name,
                episode_id=f"trial_{t_num}",
                suite=suite,
                success=success,
                reward=reward,
                steps=steps,
                video_path=main_video,
                turn_videos=ordered_videos,
                feedback_images=sorted(feedback_images),
                code_path=code_path,
                summary_path=summary_path,
                extra_files=sorted(extra_files),
                regenerations=regenerations,
                duration_s=duration_s,
                source_file=source_file,
                instruction=instruction,
                metadata=meta,
            )
        )

    return model_name, benchmark, suite, episodes, raw_files


def merge_capx_runs(
    parsed_units: list[tuple[str, str, BenchmarkType, str, list[EpisodeRecord], list[str]]],
) -> list[EvalRun]:
    """Merge segmented CaP-X task directories into per-model EvalRuns.

    Each item in parsed_units is (task_dir, model_name, benchmark, suite, episodes, raw_files).
    """
    # Check if the same model appears under multiple benchmarks
    benchmarks_per_model: dict[str, set[BenchmarkType]] = {}
    for _, model_name, bench, _, _, _ in parsed_units:
        benchmarks_per_model.setdefault(model_name, set()).add(bench)

    grouped: dict[tuple[str, BenchmarkType], EvalRun] = {}
    seen_ep_keys: dict[tuple[str, BenchmarkType], set[tuple[str, str]]] = {}
    suites_per_run: dict[tuple[str, BenchmarkType], set[str]] = {}

    for task_dir, model_name, bench, suite, episodes, raw_files in parsed_units:
        key = (model_name, bench)
        if key not in grouped:
            multi_bench = len(benchmarks_per_model.get(model_name, set())) > 1
            run_id = f"{model_name} ({bench.value})" if multi_bench else model_name
            grouped[key] = EvalRun(
                run_id=run_id,
                name=model_name,
                root_path=task_dir,
                benchmark=bench,
                model_name=model_name,
            )
            seen_ep_keys[key] = set()
            suites_per_run[key] = set()

        run = grouped[key]
        if suite:
            suites_per_run[key].add(suite)
        for rf in raw_files:
            if rf not in run.raw_files:
                run.raw_files.append(rf)

        for ep in episodes:
            dedup_key = (ep.task, ep.episode_id)
            if dedup_key in seen_ep_keys[key]:
                continue
            seen_ep_keys[key].add(dedup_key)
            ep.run_id = run.run_id
            run.episodes.append(ep)

    runs: list[EvalRun] = []
    for key, run in sorted(grouped.items(), key=lambda kv: kv[1].run_id):
        suites = sorted(suites_per_run[key])
        run.suite = ", ".join(suites) if suites else ""
        run.episodes.sort(key=lambda e: (e.suite, e.task, e.episode_id))
        run.raw_files.sort()
        runs.append(run)

    return runs
