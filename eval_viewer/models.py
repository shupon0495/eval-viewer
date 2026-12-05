"""Core data models for evaluation runs and episodes."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class BenchmarkType(str, Enum):
    """Supported benchmark families."""

    ROBOSUITE = "robosuite"
    LIBERO = "libero"
    UNKNOWN = "unknown"


@dataclass
class EpisodeRecord:
    """Single evaluation rollout / episode."""

    run_id: str
    benchmark: BenchmarkType
    task: str
    episode_id: str
    suite: str = ""
    success: bool | None = None
    reward: float | None = None
    steps: int | None = None
    video_path: str | None = None
    turn_videos: list[str] = field(default_factory=list)
    feedback_images: list[str] = field(default_factory=list)
    code_path: str | None = None
    summary_path: str | None = None
    extra_files: list[str] = field(default_factory=list)
    regenerations: int | None = None
    duration_s: float | None = None
    source_file: str | None = None
    instruction: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def status_label(self) -> str:
        if self.success is True:
            return "Success"
        if self.success is False:
            return "Failure"
        return "Unknown"


@dataclass
class TaskSummary:
    """Aggregated metrics for a single task within a run."""

    run_id: str
    benchmark: BenchmarkType
    task: str
    suite: str = ""
    num_episodes: int = 0
    num_successes: int = 0
    success_rate: float | None = None
    avg_reward: float | None = None
    avg_steps: float | None = None
    source_file: str | None = None


@dataclass
class EvalRun:
    """Collection of evaluation results for one model / checkpoint / experiment."""

    run_id: str
    name: str
    root_path: str
    benchmark: BenchmarkType = BenchmarkType.UNKNOWN
    suite: str = ""
    model_name: str = ""
    checkpoint: str = ""
    episodes: list[EpisodeRecord] = field(default_factory=list)
    task_summaries: list[TaskSummary] = field(default_factory=list)
    raw_files: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def overall_success_rate(self) -> float | None:
        """Compute overall success rate in [0.0, 1.0] from episodes or task summaries."""
        known = [ep.success for ep in self.episodes if ep.success is not None]
        if known:
            return sum(1 for s in known if s) / len(known)

        rates = [ts.success_rate for ts in self.task_summaries if ts.success_rate is not None]
        if rates:
            weighted_num = sum(
                (ts.success_rate or 0.0) * ts.num_episodes
                for ts in self.task_summaries
                if ts.success_rate is not None and ts.num_episodes > 0
            )
            total_eps = sum(
                ts.num_episodes
                for ts in self.task_summaries
                if ts.success_rate is not None and ts.num_episodes > 0
            )
            if total_eps > 0:
                return weighted_num / total_eps
            return sum(rates) / len(rates)
        return None

    @property
    def total_episodes(self) -> int:
        if self.episodes:
            return len(self.episodes)
        return sum(ts.num_episodes for ts in self.task_summaries)
