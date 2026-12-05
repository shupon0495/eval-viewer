"""Tests for analytics tables and Plotly chart builders."""

from __future__ import annotations

from eval_viewer.analytics import (
    build_episodes_df,
    build_run_summary_df,
    build_task_metrics_df,
    build_task_pivot_df,
    make_overall_bar_chart,
    make_task_comparison_chart,
    make_task_heatmap,
)
from eval_viewer.models import BenchmarkType, EpisodeRecord, EvalRun, TaskSummary


def test_analytics_tables_and_figures() -> None:
    runs = [
        EvalRun(
            run_id="robosuite/model_a",
            name="model_a",
            root_path="robosuite/model_a",
            benchmark=BenchmarkType.ROBOSUITE,
            model_name="ModelA",
            episodes=[
                EpisodeRecord(
                    run_id="robosuite/model_a",
                    benchmark=BenchmarkType.ROBOSUITE,
                    task="Lift",
                    episode_id="ep_000",
                    success=True,
                    reward=1.0,
                    steps=95,
                    video_path="robosuite/model_a/videos/lift_ep0.gif",
                ),
            ],
            task_summaries=[
                TaskSummary(
                    run_id="robosuite/model_a",
                    benchmark=BenchmarkType.ROBOSUITE,
                    task="Can",
                    num_episodes=10,
                    num_successes=9,
                    success_rate=0.9,
                    avg_reward=0.95,
                    avg_steps=100.0,
                ),
            ],
        )
    ]

    run_df = build_run_summary_df(runs)
    task_df = build_task_metrics_df(runs)
    pivot_df = build_task_pivot_df(task_df)
    ep_df = build_episodes_df(runs)

    assert len(run_df) == 1
    assert len(task_df) == 2
    assert "robosuite/model_a" in pivot_df.columns
    assert len(ep_df) == 1
    assert ep_df.iloc[0]["Has Video"] == "Yes"

    # Ensure Plotly figures build cleanly
    assert make_overall_bar_chart(run_df) is not None
    assert make_task_comparison_chart(task_df) is not None
    assert make_task_heatmap(task_df) is not None
