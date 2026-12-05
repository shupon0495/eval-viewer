"""Aggregation tables and Plotly visualizations for robosuite & LIBERO evaluations."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from eval_viewer.models import EpisodeRecord, EvalRun


def build_task_metrics_df(runs: list[EvalRun]) -> pd.DataFrame:
    """Build a long-form DataFrame of per-(run, task) metrics."""
    rows: list[dict[str, object]] = []

    for run in runs:
        ep_by_task: dict[str, list[EpisodeRecord]] = {}
        for ep in run.episodes:
            ep_by_task.setdefault(ep.task, []).append(ep)

        seen_tasks: set[str] = set()
        for task, eps in sorted(ep_by_task.items()):
            seen_tasks.add(task)
            known_succ = [e.success for e in eps if e.success is not None]
            rewards = [e.reward for e in eps if e.reward is not None]
            steps = [e.steps for e in eps if e.steps is not None]
            n_succ = sum(1 for s in known_succ if s)
            sr = (n_succ / len(known_succ) * 100.0) if known_succ else None
            rows.append(
                {
                    "Run": run.run_id,
                    "Benchmark": run.benchmark.value,
                    "Suite": next((e.suite for e in eps if e.suite), run.suite),
                    "Task": task,
                    "Episodes": len(eps),
                    "Successes": n_succ,
                    "Success Rate (%)": round(sr, 2) if sr is not None else None,
                    "Avg Reward": round(sum(rewards) / len(rewards), 3) if rewards else None,
                    "Avg Steps": round(sum(steps) / len(steps), 1) if steps else None,
                }
            )

        for ts in run.task_summaries:
            if ts.task in seen_tasks:
                continue
            sr_pct = round(ts.success_rate * 100.0, 2) if ts.success_rate is not None else None
            rows.append(
                {
                    "Run": run.run_id,
                    "Benchmark": ts.benchmark.value,
                    "Suite": ts.suite or run.suite,
                    "Task": ts.task,
                    "Episodes": ts.num_episodes,
                    "Successes": ts.num_successes,
                    "Success Rate (%)": sr_pct,
                    "Avg Reward": round(ts.avg_reward, 3) if ts.avg_reward is not None else None,
                    "Avg Steps": round(ts.avg_steps, 1) if ts.avg_steps is not None else None,
                }
            )

    columns = [
        "Run",
        "Benchmark",
        "Suite",
        "Task",
        "Episodes",
        "Successes",
        "Success Rate (%)",
        "Avg Reward",
        "Avg Steps",
    ]
    return pd.DataFrame(rows, columns=columns)


def build_run_summary_df(runs: list[EvalRun]) -> pd.DataFrame:
    """Build a summary table with one row per evaluation run."""
    task_df = build_task_metrics_df(runs)
    rows: list[dict[str, object]] = []

    for run in runs:
        sub = task_df[task_df["Run"] == run.run_id] if not task_df.empty else pd.DataFrame()
        sr = run.overall_success_rate
        avg_reward = None
        avg_steps = None
        if not sub.empty:
            if sub["Avg Reward"].notna().any():
                avg_reward = round(float(sub["Avg Reward"].dropna().mean()), 3)
            if sub["Avg Steps"].notna().any():
                avg_steps = round(float(sub["Avg Steps"].dropna().mean()), 1)

        rows.append(
            {
                "Run": run.run_id,
                "Benchmark": run.benchmark.value,
                "Suite": run.suite or "-",
                "Model": run.model_name or run.name,
                "Checkpoint": run.checkpoint or "-",
                "Tasks": int(sub["Task"].nunique()) if not sub.empty else 0,
                "Episodes": run.total_episodes,
                "Success Rate (%)": round(sr * 100.0, 2) if sr is not None else None,
                "Avg Reward": avg_reward,
                "Avg Steps": avg_steps,
            }
        )

    columns = [
        "Run",
        "Benchmark",
        "Suite",
        "Model",
        "Checkpoint",
        "Tasks",
        "Episodes",
        "Success Rate (%)",
        "Avg Reward",
        "Avg Steps",
    ]
    return pd.DataFrame(rows, columns=columns)


def build_task_pivot_df(task_df: pd.DataFrame) -> pd.DataFrame:
    """Pivot table: Task (rows) x Run (columns) of Success Rate (%)."""
    if task_df.empty or task_df["Success Rate (%)"].isna().all():
        return pd.DataFrame(columns=["Task"])

    pivot = task_df.pivot_table(
        index="Task",
        columns="Run",
        values="Success Rate (%)",
        aggfunc="mean",
    ).round(2)

    mean_row = pivot.mean(axis=0).round(2)
    pivot.loc["Mean"] = mean_row
    pivot = pivot.reset_index()
    pivot.columns.name = None
    return pivot


def build_episodes_df(runs: list[EvalRun]) -> pd.DataFrame:
    """Build a flat DataFrame of all episodes across runs."""
    rows: list[dict[str, object]] = []
    for run in runs:
        for idx, ep in enumerate(run.episodes):
            rows.append(
                {
                    "Run": run.run_id,
                    "Benchmark": ep.benchmark.value,
                    "Suite": ep.suite or "-",
                    "Task": ep.task,
                    "Episode": ep.episode_id,
                    "Status": ep.status_label,
                    "Reward": round(ep.reward, 3) if ep.reward is not None else None,
                    "Steps": ep.steps,
                    "Regens": ep.regenerations,
                    "Has Video": "Yes" if ep.video_path else "No",
                    "_video_path": ep.video_path or "",
                    "_episode_index": idx,
                }
            )
    columns = [
        "Run",
        "Benchmark",
        "Suite",
        "Task",
        "Episode",
        "Status",
        "Reward",
        "Steps",
        "Regens",
        "Has Video",
        "_video_path",
        "_episode_index",
    ]
    return pd.DataFrame(rows, columns=columns)


def _empty_figure(title: str, message: str = "表示するデータがありません") -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=14, color="#6b7280"),
    )
    fig.update_layout(
        title=title,
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        height=340,
        template="plotly_white",
    )
    return fig


def make_overall_bar_chart(run_df: pd.DataFrame) -> go.Figure:
    """Bar chart of overall success rate (%) per run, colored by benchmark."""
    if run_df.empty or run_df["Success Rate (%)"].isna().all():
        return _empty_figure("モデル / Run 別 全体成功率 (%)")

    plot_df = run_df.dropna(subset=["Success Rate (%)"]).copy()
    fig = go.Figure()

    color_map = {
        "libero": "#2563eb",
        "robosuite": "#059669",
        "unknown": "#6b7280",
    }

    for bench, group in plot_df.groupby("Benchmark"):
        fig.add_trace(
            go.Bar(
                name=str(bench),
                x=group["Run"],
                y=group["Success Rate (%)"],
                text=group["Success Rate (%)"].map(lambda v: f"{v:.1f}%"),
                textposition="outside",
                marker_color=color_map.get(str(bench), "#6366f1"),
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    "Benchmark: " + str(bench) + "<br>"
                    "Success Rate: %{y:.1f}%<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        title="モデル / Run 別 全体成功率 (%)",
        xaxis_title="Run",
        yaxis_title="Success Rate (%)",
        yaxis=dict(range=[0, 110]),
        barmode="group",
        height=380,
        template="plotly_white",
        legend_title="Benchmark",
        margin=dict(t=55, b=80, l=55, r=25),
    )
    return fig


def make_task_comparison_chart(task_df: pd.DataFrame) -> go.Figure:
    """Grouped bar chart comparing runs across individual tasks."""
    if task_df.empty or task_df["Success Rate (%)"].isna().all():
        return _empty_figure("タスク別 成功率比較 (%)")

    plot_df = task_df.dropna(subset=["Success Rate (%)"]).copy()
    fig = go.Figure()

    for run_id, group in plot_df.groupby("Run"):
        fig.add_trace(
            go.Bar(
                name=str(run_id),
                x=group["Task"],
                y=group["Success Rate (%)"],
                text=group["Success Rate (%)"].map(lambda v: f"{v:.0f}%"),
                textposition="auto",
            )
        )

    fig.update_layout(
        title="タスク別 成功率比較 (%)",
        xaxis_title="Task",
        yaxis_title="Success Rate (%)",
        yaxis=dict(range=[0, 110]),
        barmode="group",
        height=420,
        template="plotly_white",
        legend_title="Run",
        margin=dict(t=55, b=110, l=55, r=25),
    )
    fig.update_xaxes(tickangle=-25)
    return fig


def make_task_heatmap(task_df: pd.DataFrame) -> go.Figure:
    """Heatmap of Success Rate (%) across Tasks (Y) and Runs (X)."""
    if task_df.empty or task_df["Success Rate (%)"].isna().all():
        return _empty_figure("タスク × Run 成功率ヒートマップ")

    pivot = task_df.pivot_table(
        index="Task",
        columns="Run",
        values="Success Rate (%)",
        aggfunc="mean",
    )
    if pivot.empty:
        return _empty_figure("タスク × Run 成功率ヒートマップ")

    z_vals = pivot.values
    text_vals = [[f"{v:.1f}%" if pd.notna(v) else "-" for v in row] for row in z_vals]

    fig = go.Figure(
        data=go.Heatmap(
            z=z_vals,
            x=list(pivot.columns),
            y=list(pivot.index),
            text=text_vals,
            texttemplate="%{text}",
            colorscale="YlGn",
            zmin=0,
            zmax=100,
            colorbar=dict(title="SR (%)"),
            hovertemplate="Task: %{y}<br>Run: %{x}<br>SR: %{text}<extra></extra>",
        )
    )
    fig.update_layout(
        title="タスク × Run 成功率ヒートマップ (%)",
        xaxis_title="Run",
        yaxis_title="Task",
        height=max(360, 42 * len(pivot.index) + 120),
        template="plotly_white",
        margin=dict(t=55, b=80, l=180, r=25),
    )
    return fig
