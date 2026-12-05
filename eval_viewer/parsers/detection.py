"""Benchmark, suite, task, and filename inference utilities for robosuite and LIBERO."""

from __future__ import annotations

import re
from pathlib import PurePosixPath

from eval_viewer.models import BenchmarkType

LIBERO_SUITES = (
    "libero_spatial",
    "libero_object",
    "libero_goal",
    "libero_10",
    "libero_90",
    "libero_long",
)

ROBOSUITE_TASKS = {
    "lift",
    "cubelifting",
    "cuberestack",
    "cubestack",
    "stack",
    "nutassembly",
    "nutassemblysingle",
    "nutassemblysquare",
    "nutassemblyround",
    "pickplace",
    "pickplacesingle",
    "pickplacemilk",
    "pickplacebread",
    "pickplacecereal",
    "pickplacecan",
    "door",
    "wipe",
    "spillwipe",
    "twoarmlift",
    "twoarmpeginhole",
    "twoarmhandover",
    "twoarmtransport",
    "can",
    "square",
    "transport",
    "toolhang",
    "coffee",
    "threading",
    "threepieceassembly",
    "mugcleanup",
    "kitchen",
    "hammercleanup",
}

VIDEO_EXTENSIONS = {".mp4", ".gif", ".webm", ".mov"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
METRIC_EXTENSIONS = {".json", ".csv", ".txt", ".log"}
TEXT_VIEWABLE_EXTENSIONS = {
    ".json",
    ".jsonl",
    ".yaml",
    ".yml",
    ".txt",
    ".log",
    ".csv",
    ".py",
    ".sh",
    ".md",
    ".toml",
    ".html",
    ".xml",
    ".cfg",
    ".ini",
}
ARCHIVE_EXTENSIONS = {".zip", ".zst", ".gz", ".tar", ".tgz", ".bz2", ".xz"}


def _norm_token(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def detect_libero_suite(text: str) -> str:
    """Extract a LIBERO suite name if present in text/path."""
    lower = text.lower().replace("-", "_")
    for suite in LIBERO_SUITES:
        if suite in lower:
            return suite
    return ""


def detect_benchmark(
    text: str,
    explicit: str | None = None,
    task_names: list[str] | None = None,
) -> BenchmarkType:
    """Infer whether a run or record belongs to LIBERO or robosuite."""
    if explicit:
        ex = explicit.strip().lower()
        if "libero" in ex:
            return BenchmarkType.LIBERO
        if "robosuite" in ex or "robomimic" in ex:
            return BenchmarkType.ROBOSUITE

    lower = text.lower()
    if "libero" in lower or detect_libero_suite(lower):
        return BenchmarkType.LIBERO
    if "robosuite" in lower or "robomimic" in lower:
        return BenchmarkType.ROBOSUITE

    if task_names:
        for task in task_names:
            t_lower = task.lower()
            if "libero" in t_lower or detect_libero_suite(t_lower):
                return BenchmarkType.LIBERO
            t_norm = _norm_token(task)
            if t_norm in ROBOSUITE_TASKS or any(
                t_norm.startswith(rt + "d") for rt in ("square", "stack", "threading", "coffee")
            ):
                return BenchmarkType.ROBOSUITE

    return BenchmarkType.UNKNOWN


def parse_bool(value: object) -> bool | None:
    """Flexibly parse booleans from JSON/CSV/text values."""
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        if value in (0, 0.0):
            return False
        if value in (1, 1.0):
            return True
        return None
    s = str(value).strip().lower()
    if s in {"true", "1", "yes", "y", "success", "succeeded", "succ", "pass", "passed", "solved"}:
        return True
    if s in {"false", "0", "no", "n", "fail", "failed", "failure", "unsolved"}:
        return False
    return None


def parse_float(value: object) -> float | None:
    """Safely parse a float, returning None if invalid."""
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def parse_int(value: object) -> int | None:
    """Safely parse an int, returning None if invalid."""
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def normalize_rate(value: float | None) -> float | None:
    """Normalize a success rate to [0.0, 1.0] (converts percentages like 85.0 -> 0.85)."""
    if value is None:
        return None
    if value > 1.0 and value <= 100.0:
        return value / 100.0
    return max(0.0, min(1.0, value))


def parse_video_filename(rel_path: str) -> dict[str, object]:
    """Extract task, episode_id, success, and suite hints from a video path.

    Handles common conventions such as:
    - OpenVLA/LIBERO: `2026_05_01--episode=3--success=True--task=pick_up_the_black_bowl.mp4`
    - robosuite: `Lift/ep_001_success.mp4` or `Lift_ep002_fail.gif`
    """
    p = PurePosixPath(rel_path)
    stem = p.stem
    parent = p.parent.name if p.parent.name not in ("", ".", "videos", "rollouts", "media") else ""

    # Success detection
    success: bool | None = None
    m_succ = re.search(r"success[=_-]?(true|false|1|0)", stem, re.IGNORECASE)
    if m_succ:
        success = parse_bool(m_succ.group(1))
    elif re.search(r"(?:^|[_\-\s])(success|succ|pass|solved)(?:$|[_\-\s])", stem, re.IGNORECASE):
        success = True
    elif re.search(r"(?:^|[_\-\s])(fail|failed|failure)(?:$|[_\-\s])", stem, re.IGNORECASE):
        success = False

    # Episode ID detection
    episode_id = ""
    m_ep = re.search(r"(?:episode|ep|rollout|trial)[=_-]?(\d+)", stem, re.IGNORECASE)
    if m_ep:
        episode_id = m_ep.group(1)

    # Task detection
    task = ""
    m_task = re.search(r"task[=_-](.+?)(?:--|$)", stem, re.IGNORECASE)
    if m_task:
        task = m_task.group(1).strip("_- ")
    elif parent:
        task = parent
    else:
        # Strip episode/success tokens from stem
        cleaned = re.sub(r"(?:episode|ep|rollout|trial)[=_-]?\d+", "", stem, flags=re.IGNORECASE)
        cleaned = re.sub(
            r"success[=_-]?(?:true|false|1|0)|(?:^|[_\-\s])(?:success|succ|fail|failed|failure)(?:$|[_\-\s])",
            "",
            cleaned,
            flags=re.IGNORECASE,
        )
        cleaned = re.sub(r"[_\-\s]+", "_", cleaned).strip("_- ")
        task = cleaned or stem

    suite = detect_libero_suite(rel_path)
    return {
        "task": task,
        "episode_id": episode_id or stem,
        "success": success,
        "suite": suite,
    }
