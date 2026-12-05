"""Shared parsing helpers and filename inference for robosuite and LIBERO."""

from __future__ import annotations

import re
from pathlib import PurePosixPath

from eval_viewer.parsers.detection import (
    ARCHIVE_EXTENSIONS,
    IMAGE_EXTENSIONS,
    LIBERO_SUITES,
    METRIC_EXTENSIONS,
    ROBOSUITE_TASKS,
    VIDEO_EXTENSIONS,
    detect_benchmark,
    detect_libero_suite,
    normalize_rate,
    parse_bool,
    parse_float,
    parse_int,
)

__all__ = [
    "ARCHIVE_EXTENSIONS",
    "IMAGE_EXTENSIONS",
    "LIBERO_SUITES",
    "METRIC_EXTENSIONS",
    "ROBOSUITE_TASKS",
    "VIDEO_EXTENSIONS",
    "detect_benchmark",
    "detect_libero_suite",
    "normalize_rate",
    "parse_bool",
    "parse_float",
    "parse_int",
    "parse_video_filename",
]


def parse_video_filename(rel_path: str, run_root: str = "") -> dict[str, object]:
    """Extract task, episode_id, success, and suite hints from a video path.

    Handles common conventions such as:
    - OpenVLA/LIBERO: `2026_01_01--episode=3--success=True--task=pick_up_bowl.mp4`
    - robosuite: `videos/Lift/ep_001_success.mp4` or `Lift_ep002_fail.gif`
    """
    sub_path = rel_path
    if run_root:
        prefix = run_root.rstrip("/") + "/"
        if sub_path.startswith(prefix):
            sub_path = sub_path[len(prefix) :]

    p = PurePosixPath(sub_path)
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

    # Episode ID detection (normalize numeric IDs to ep_001 format)
    episode_id = ""
    m_ep = re.search(r"(?:episode|ep|rollout|trial)[=_-]?(\d+)", stem, re.IGNORECASE)
    if m_ep:
        episode_id = f"ep_{int(m_ep.group(1)):03d}"

    # Task detection
    task = ""
    m_task = re.search(r"task[=_-](.+?)(?:--|$)", stem, re.IGNORECASE)
    if m_task:
        task = m_task.group(1).strip("_- ")
    elif parent:
        task = parent
    else:
        cleaned = re.sub(r"^\d{4}[_-]\d{2}[_-]\d{2}(?:[_-]\d{2}[_-]\d{2}[_-]\d{2})?", "", stem)
        cleaned = re.sub(r"(?:episode|ep|rollout|trial)[=_-]?\d+", "", cleaned, flags=re.IGNORECASE)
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
