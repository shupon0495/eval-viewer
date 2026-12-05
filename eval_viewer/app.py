"""Gradio web application for viewing robosuite & LIBERO evaluation results."""

from __future__ import annotations

import posixpath
import threading
from dataclasses import dataclass, field, replace
from pathlib import Path

import gradio as gr
import pandas as pd

from eval_viewer.analytics import (
    build_episodes_df,
    build_run_summary_df,
    build_task_metrics_df,
    build_task_pivot_df,
    make_overall_bar_chart,
    make_task_comparison_chart,
    make_task_heatmap,
)
from eval_viewer.datasource import DataSource, LocalDataSource, SSHConfig, SSHDataSource
from eval_viewer.models import EvalRun
from eval_viewer.parsers import discover_runs, find_unextracted_archives

EPISODE_DISPLAY_COLS = [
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
]


def _collect_unique_suites(runs: list[EvalRun]) -> list[str]:
    suites: set[str] = set()
    for r in runs:
        for ep in r.episodes:
            if ep.suite:
                suites.add(ep.suite)
        for ts in r.task_summaries:
            if ts.suite:
                suites.add(ts.suite)
        if not r.episodes and not r.task_summaries and r.suite:
            suites.add(r.suite)
    return sorted(suites)


@dataclass
class _ViewerController:
    """Holds the active DataSource and parsed EvalRuns for the local viewer."""

    datasource: DataSource | None = None
    pending_datasource: DataSource | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event)
    runs: list[EvalRun] = field(default_factory=list)
    archives: list[str] = field(default_factory=list)
    episodes_df: pd.DataFrame = field(
        default_factory=lambda: pd.DataFrame(columns=EPISODE_DISPLAY_COLS)
    )
    filtered_episodes_df: pd.DataFrame = field(
        default_factory=lambda: pd.DataFrame(columns=EPISODE_DISPLAY_COLS)
    )

    def request_cancel(self) -> str:
        """Signal any in-progress load to abort and close pending remote connections."""
        self.cancel_event.set()
        pending = self.pending_datasource
        self.pending_datasource = None
        if pending is not None:
            try:
                pending.close()
            except Exception:
                pass
        return "⏹ 読み込みを停止しました。"

    def set_datasource(self, ds: DataSource) -> str:
        self.cancel_event.clear()
        self.pending_datasource = ds
        try:
            runs = discover_runs(ds, cancel_event=self.cancel_event)
            if self.cancel_event.is_set():
                raise InterruptedError("ユーザーにより読み込みが停止されました。")
            archives = find_unextracted_archives(ds)
        except InterruptedError:
            try:
                ds.close()
            except Exception:
                pass
            self.pending_datasource = None
            return "⏹ 読み込みを停止しました。"
        except Exception:
            try:
                ds.close()
            except Exception:
                pass
            self.pending_datasource = None
            raise

        self.pending_datasource = None
        if self.datasource is not None and self.datasource is not ds:
            try:
                self.datasource.close()
            except Exception:
                pass
        self.datasource = ds
        self.runs = runs
        self.archives = archives
        self.episodes_df = build_episodes_df(self.runs)
        self.filtered_episodes_df = self.episodes_df.head(200).copy()
        total_eps = sum(r.total_episodes for r in self.runs)
        msg = (
            f"読み込み完了: `{ds.root_display}` — "
            f"**{len(self.runs)} Runs** / **{total_eps} Episodes**"
        )
        if self.archives:
            shown = ", ".join(f"`{a}`" for a in self.archives[:5])
            extra = f" 他{len(self.archives) - 5}件" if len(self.archives) > 5 else ""
            msg += f"\n\n> ⚠️ 未展開のアーカイブファイルが見つかりました: {shown}{extra}（展開すると集計に含まれます）"
        return msg

    def filter_runs(
        self,
        benchmark: str,
        suite: str,
        selected_runs: list[str] | None,
    ) -> list[EvalRun]:
        res = self.runs
        if selected_runs:
            sel = set(selected_runs)
            res = [r for r in res if r.run_id in sel]
        if benchmark and benchmark != "All":
            res = [r for r in res if r.benchmark.value == benchmark]

        if suite and suite != "All":
            sliced: list[EvalRun] = []
            for r in res:
                eps = [e for e in r.episodes if (e.suite or "-") == suite]
                tss = [t for t in r.task_summaries if (t.suite or r.suite or "-") == suite]
                if eps or tss or (not r.episodes and not r.task_summaries and (r.suite or "-") == suite):
                    sliced.append(
                        replace(
                            r,
                            suite=suite,
                            episodes=eps,
                            task_summaries=tss,
                        )
                    )
            res = sliced
        return res

    def kpi_markdown(self, runs: list[EvalRun]) -> str:
        if not runs:
            return "データがありません。上のデータソース設定からディレクトリを読み込んでください。"
        task_df = build_task_metrics_df(runs)
        n_tasks = int(task_df["Task"].nunique()) if not task_df.empty else 0
        n_eps = sum(r.total_episodes for r in runs)
        rates = [r.overall_success_rate for r in runs if r.overall_success_rate is not None]
        mean_sr = f"{sum(rates) / len(rates) * 100:.1f}%" if rates else "N/A"
        return (
            f"### 概要サマリー\n"
            f"- **表示中 Runs**: {len(runs)}\n"
            f"- **ユニークタスク数**: {n_tasks}\n"
            f"- **総エピソード数**: {n_eps}\n"
            f"- **平均成功率**: {mean_sr}"
        )


def create_app(initial_root: str | Path | None = None) -> gr.Blocks:
    """Build and return the Gradio Blocks application."""
    ctrl = _ViewerController()
    initial_status = "ローカルディレクトリを指定して「読み込み」を押してください。"
    initial_root_str = str(Path(initial_root).expanduser().resolve()) if initial_root else ""

    if initial_root_str:
        try:
            initial_status = ctrl.set_datasource(LocalDataSource(initial_root_str))
        except Exception as exc:
            initial_status = f"初期ディレクトリの読み込みに失敗しました: {exc}"

    def _compute_overview(benchmark: str, suite: str, selected_runs: list[str]):
        runs = ctrl.filter_runs(benchmark, suite, selected_runs)
        run_df = build_run_summary_df(runs)
        task_df = build_task_metrics_df(runs)
        pivot_df = build_task_pivot_df(task_df)
        return (
            ctrl.kpi_markdown(runs),
            run_df,
            make_overall_bar_chart(run_df),
            make_task_comparison_chart(task_df),
            make_task_heatmap(task_df),
            pivot_df,
        )

    def _filter_episodes(
        run_filter: str,
        bench_filter: str,
        suite_filter_ep: str,
        task_filter: str,
        status_filter: str,
        sort_by: str,
        max_rows: str,
        query: str,
    ):
        df = ctrl.episodes_df
        if df.empty:
            ctrl.filtered_episodes_df = df
            return df[EPISODE_DISPLAY_COLS], "0 件のエピソード"

        mask = pd.Series(True, index=df.index)
        if run_filter and run_filter != "All":
            mask &= df["Run"] == run_filter
        if bench_filter and bench_filter != "All":
            mask &= df["Benchmark"] == bench_filter
        if suite_filter_ep and suite_filter_ep != "All":
            mask &= df["Suite"] == suite_filter_ep
        if task_filter and task_filter != "All":
            mask &= df["Task"] == task_filter
        if status_filter and status_filter != "All":
            mask &= df["Status"] == status_filter
        if query and query.strip():
            q = query.strip().lower()
            mask &= (
                df["Task"].str.lower().str.contains(q, na=False)
                | df["Run"].str.lower().str.contains(q, na=False)
                | df["Episode"].str.lower().str.contains(q, na=False)
            )
        filtered = df[mask].copy()
        total_matched = len(filtered)

        if sort_by == "失敗優先 (Failures First)":
            order_map = {"Failure": 0, "Unknown": 1, "Success": 2}
            filtered["_sort_key"] = filtered["Status"].map(lambda s: order_map.get(s, 3))
            filtered = filtered.sort_values(by=["_sort_key", "Task", "Episode"]).drop(columns=["_sort_key"])
        elif sort_by == "リトライ回数順 (Regens Desc)":
            filtered = filtered.sort_values(by=["Regens", "Steps"], ascending=[False, False], na_position="last")
        elif sort_by == "ステップ数順 (Steps Desc)":
            filtered = filtered.sort_values(by=["Steps"], ascending=False, na_position="last")

        if max_rows and max_rows != "All":
            limit = int(max_rows)
            filtered = filtered.head(limit)

        filtered = filtered.reset_index(drop=True)
        ctrl.filtered_episodes_df = filtered
        count_label = (
            f"**{len(filtered)} / {total_matched} 件を表示中**（行をクリックすると動画・生成コード・ログを表示します）"
        )
        return filtered[EPISODE_DISPLAY_COLS], count_label

    def _render_media_path(rel_video_path: str):
        video_update = gr.update(value=None, visible=False)
        gif_update = gr.update(value=None, visible=False)
        err_msg = ""
        if rel_video_path and ctrl.datasource is not None:
            try:
                local_media = ctrl.datasource.materialize_local(rel_video_path)
                if local_media.suffix.lower() == ".gif":
                    gif_update = gr.update(value=str(local_media), visible=True)
                else:
                    video_update = gr.update(value=str(local_media), visible=True)
            except Exception as exc:
                err_msg = f"\n\n> 動画の読み込みに失敗しました: `{exc}`"
        return video_update, gif_update, err_msg

    def _after_load(status_msg: str):
        all_runs = [r.run_id for r in ctrl.runs]
        suites = ["All"] + _collect_unique_suites(ctrl.runs)
        tasks = ["All"] + (
            sorted({str(t) for t in ctrl.episodes_df["Task"].dropna().unique()})
            if not ctrl.episodes_df.empty
            else []
        )
        raw_run_default = all_runs[0] if all_runs else None
        raw_files = ctrl.runs[0].raw_files[:200] if ctrl.runs else []
        raw_file_default = raw_files[0] if raw_files else None
        raw_content = ""
        if raw_file_default and ctrl.datasource is not None:
            try:
                raw_content = ctrl.datasource.read_text(raw_file_default)
            except Exception as exc:
                raw_content = f"読み込みエラー: {exc}"

        kpi, run_df, fig_bar, fig_task, fig_heat, pivot_df = _compute_overview("All", "All", [])
        ep_table, ep_count_md = _filter_episodes(
            "All", "All", "All", "All", "All", "デフォルト順", "200", ""
        )

        return (
            status_msg,
            gr.update(choices=suites, value="All"),
            gr.update(choices=all_runs, value=[]),
            kpi,
            run_df,
            fig_bar,
            fig_task,
            fig_heat,
            pivot_df,
            gr.update(choices=["All", *all_runs], value="All"),
            gr.update(choices=suites, value="All"),
            gr.update(choices=tasks, value="All"),
            ep_table,
            ep_count_md,
            gr.update(choices=all_runs, value=raw_run_default),
            gr.update(choices=raw_files, value=raw_file_default),
            raw_content,
        )

    def _load_local(local_path: str):
        if not local_path or not local_path.strip():
            return _after_load("ローカルディレクトリのパスを入力してください。")
        try:
            msg = ctrl.set_datasource(LocalDataSource(local_path.strip()))
        except Exception as exc:
            msg = f"ローカル読み込みエラー: {exc}"
        return _after_load(msg)

    def _load_ssh(
        host: str,
        port: int,
        username: str,
        remote_root: str,
        key_path: str,
        password: str,
    ):
        if not host.strip() or not remote_root.strip():
            return _after_load(
                "SSH接続には Host と Remote Directory が必要です（Username は ~/.ssh/config に定義済みなら省略可）。"
            )
        try:
            cfg = SSHConfig(
                host=host.strip(),
                port=int(port or 22),
                username=username.strip(),
                remote_root=remote_root.strip(),
                key_filename=key_path.strip() or None,
                password=password or None,
            )
            msg = ctrl.set_datasource(SSHDataSource(cfg))
        except Exception as exc:
            msg = f"SSH接続エラー: {exc}"
        return _after_load(msg)

    def _on_select_episode(evt: gr.SelectData):
        empty_ret = (
            gr.update(choices=[], value=None, visible=False),
            gr.update(value=None, visible=False),
            gr.update(value=None, visible=False),
            "エピソードを選択してください。",
            {},
            "# code.py はありません",
            "summary.txt はありません",
            [],
        )
        if evt.index is None or ctrl.filtered_episodes_df.empty:
            return empty_ret
        row_idx = evt.index[0] if isinstance(evt.index, (list, tuple)) else int(evt.index)
        if row_idx < 0 or row_idx >= len(ctrl.filtered_episodes_df):
            return empty_ret

        row = ctrl.filtered_episodes_df.iloc[row_idx]
        run_id = row["Run"]
        ep_idx = int(row["_episode_index"])
        run_obj = next((r for r in ctrl.runs if r.run_id == run_id), None)
        if run_obj is None or ep_idx >= len(run_obj.episodes):
            return empty_ret

        ep = run_obj.episodes[ep_idx]
        info_lines = [
            f"### {ep.task} (`{ep.episode_id}`)",
            f"- **Run**: `{ep.run_id}` (`{ep.benchmark.value}` / `{ep.suite or '-'}`)",
            f"- **Status**: **{ep.status_label}** | **Reward**: `{ep.reward}` | **Steps**: `{ep.steps}`",
        ]
        if ep.regenerations is not None or ep.duration_s is not None:
            info_lines.append(
                f"- **Regenerations**: `{ep.regenerations}` | **Duration**: `{round(ep.duration_s, 1) if ep.duration_s else '-'}s`"
            )
        if ep.instruction:
            info_lines.append(f"- **Goal / Instruction**: {ep.instruction}")
        if ep.video_path:
            info_lines.append(f"- **Video**: `{ep.video_path}`")
        info_md = "\n".join(info_lines)

        video_choices = ep.turn_videos if ep.turn_videos else ([ep.video_path] if ep.video_path else [])
        dropdown_choices = [(posixpath.basename(vp), vp) for vp in video_choices if vp]
        selected_vid = video_choices[0] if video_choices else None
        vid_selector_update = gr.update(
            choices=dropdown_choices,
            value=selected_vid,
            visible=len(dropdown_choices) > 1,
        )

        video_update, gif_update, err_msg = _render_media_path(selected_vid or "")
        if err_msg:
            info_md += err_msg

        code_text = "# このエピソードには code.py がありません"
        if ep.code_path and ctrl.datasource is not None:
            try:
                code_text = ctrl.datasource.read_text(ep.code_path)
            except Exception as exc:
                code_text = f"# 読み込みエラー: {exc}"

        summary_text = "このエピソードには summary.txt がありません"
        if ep.summary_path and ctrl.datasource is not None:
            try:
                summary_text = ctrl.datasource.read_text(ep.summary_path)
            except Exception as exc:
                summary_text = f"読み込みエラー: {exc}"

        gallery_items: list[tuple[str, str]] = []
        if ep.feedback_images and ctrl.datasource is not None:
            for img_rel in ep.feedback_images:
                try:
                    local_img = ctrl.datasource.materialize_local(img_rel)
                    gallery_items.append((str(local_img), posixpath.basename(img_rel)))
                except Exception:
                    continue

        meta_payload = {
            "run_id": ep.run_id,
            "benchmark": ep.benchmark.value,
            "suite": ep.suite,
            "task": ep.task,
            "episode_id": ep.episode_id,
            "success": ep.success,
            "reward": ep.reward,
            "steps": ep.steps,
            "regenerations": ep.regenerations,
            "duration_s": ep.duration_s,
            "source_file": ep.source_file,
            "video_path": ep.video_path,
            "turn_videos": ep.turn_videos,
            "metadata": ep.metadata,
        }
        return (
            vid_selector_update,
            video_update,
            gif_update,
            info_md,
            meta_payload,
            code_text,
            summary_text,
            gallery_items,
        )

    def _on_turn_video_change(selected_vid: str):
        if not selected_vid:
            return gr.update(value=None, visible=False), gr.update(value=None, visible=False)
        video_update, gif_update, _ = _render_media_path(selected_vid)
        return video_update, gif_update

    def _on_raw_run_change(run_id: str):
        run_obj = next((r for r in ctrl.runs if r.run_id == run_id), None)
        if run_obj is None or not run_obj.raw_files:
            return gr.update(choices=[], value=None), ""
        capped = run_obj.raw_files[:200]
        first_file = capped[0]
        content = ""
        if ctrl.datasource is not None:
            try:
                content = ctrl.datasource.read_text(first_file)
            except Exception as exc:
                content = f"読み込みエラー: {exc}"
        return gr.update(choices=capped, value=first_file), content

    def _on_raw_file_change(file_path: str):
        if not file_path or ctrl.datasource is None:
            return ""
        try:
            return ctrl.datasource.read_text(file_path)
        except Exception as exc:
            return f"読み込みエラー: {exc}"

    with gr.Blocks(title="robosuite & LIBERO Eval Viewer") as demo:
        gr.Markdown("# robosuite & LIBERO Eval Viewer")
        status_md = gr.Markdown(initial_status)

        with gr.Accordion("データソース設定 (Local / SSH)", open=not bool(ctrl.runs)):
            source_mode = gr.Radio(
                choices=["Local", "SSH (SFTP)"],
                value="Local",
                label="接続モード",
            )
            with gr.Group(visible=True) as local_group:
                with gr.Row():
                    local_path_input = gr.Textbox(
                        label="ローカル評価結果ディレクトリ",
                        value=initial_root_str,
                        placeholder="/path/to/eval_results",
                        scale=4,
                    )
                    load_local_btn = gr.Button("読み込み / 再スキャン", variant="primary", scale=1)
                    stop_local_btn = gr.Button("読み込み停止", variant="stop", scale=1)

            with gr.Group(visible=False) as ssh_group:
                gr.Markdown(
                    "SSH/SFTP 経由でリモートサーバー上の評価結果を直接読み込みます"
                    "（`uv sync --extra ssh` が必要です）。"
                )
                with gr.Row():
                    ssh_host = gr.Textbox(
                        label="Host (または ~/.ssh/config のエイリアス)",
                        placeholder="gpu-server.example.com",
                    )
                    ssh_port = gr.Number(label="Port", value=22, precision=0)
                    ssh_user = gr.Textbox(
                        label="Username (~/.ssh/config 定義済みなら省略可)",
                        placeholder="ubuntu",
                    )
                with gr.Row():
                    ssh_remote_path = gr.Textbox(
                        label="Remote Directory",
                        placeholder="/home/ubuntu/eval_results",
                        scale=2,
                    )
                    ssh_key_path = gr.Textbox(
                        label="SSH Private Key (任意)",
                        placeholder="~/.ssh/id_ed25519",
                        scale=1,
                    )
                    ssh_password = gr.Textbox(
                        label="Password (任意)",
                        type="password",
                        scale=1,
                    )
                with gr.Row():
                    load_ssh_btn = gr.Button("SSH接続して読み込み", variant="primary", scale=3)
                    stop_ssh_btn = gr.Button("読み込み停止", variant="stop", scale=1)

        def _toggle_source_mode(mode: str):
            return gr.update(visible=(mode == "Local")), gr.update(visible=(mode == "SSH (SFTP)"))

        source_mode.change(_toggle_source_mode, inputs=[source_mode], outputs=[local_group, ssh_group])

        init_run_ids = [r.run_id for r in ctrl.runs]
        init_suites = ["All"] + _collect_unique_suites(ctrl.runs)
        init_tasks = ["All"] + (
            sorted({str(t) for t in ctrl.episodes_df["Task"].dropna().unique()})
            if not ctrl.episodes_df.empty
            else []
        )
        init_kpi, init_run_df, init_bar, init_task_fig, init_heat, init_pivot = _compute_overview(
            "All", "All", []
        )
        init_ep_count = (
            f"**{len(ctrl.filtered_episodes_df)} / {len(ctrl.episodes_df)} 件を表示中**"
            "（行をクリックすると動画・生成コード・ログを表示します）"
        )

        with gr.Tabs():
            with gr.Tab("サマリー & グラフ"):
                with gr.Row():
                    bench_filter = gr.Dropdown(
                        label="Benchmark",
                        choices=["All", "libero", "robosuite", "unknown"],
                        value="All",
                    )
                    suite_filter = gr.Dropdown(
                        label="Suite",
                        choices=init_suites,
                        value="All",
                    )
                    run_multiselect = gr.Dropdown(
                        label="比較する Run (空で全選択)",
                        choices=init_run_ids,
                        value=[],
                        multiselect=True,
                    )

                kpi_box = gr.Markdown(init_kpi)
                run_summary_table = gr.Dataframe(
                    value=init_run_df,
                    label="Run / モデル別サマリー",
                    interactive=False,
                )

                with gr.Row():
                    overall_bar_plot = gr.Plot(value=init_bar, label="全体成功率")
                with gr.Row():
                    task_bar_plot = gr.Plot(value=init_task_fig, label="タスク別比較")
                with gr.Row():
                    task_heatmap_plot = gr.Plot(value=init_heat, label="タスク × Run ヒートマップ")

                pivot_table = gr.Dataframe(
                    value=init_pivot,
                    label="タスク × Run 成功率ピボット表 (%)",
                    interactive=False,
                )

            with gr.Tab("エピソード & 動画閲覧"):
                with gr.Row():
                    ep_run_filter = gr.Dropdown(
                        label="Run", choices=["All", *init_run_ids], value="All"
                    )
                    ep_bench_filter = gr.Dropdown(
                        label="Benchmark",
                        choices=["All", "libero", "robosuite", "unknown"],
                        value="All",
                    )
                    ep_suite_filter = gr.Dropdown(
                        label="Suite", choices=init_suites, value="All"
                    )
                    ep_task_filter = gr.Dropdown(
                        label="Task", choices=init_tasks, value="All"
                    )
                with gr.Row():
                    ep_status_filter = gr.Dropdown(
                        label="Status",
                        choices=["All", "Success", "Failure", "Unknown"],
                        value="All",
                    )
                    ep_sort_dropdown = gr.Dropdown(
                        label="並び替え",
                        choices=[
                            "デフォルト順",
                            "失敗優先 (Failures First)",
                            "リトライ回数順 (Regens Desc)",
                            "ステップ数順 (Steps Desc)",
                        ],
                        value="デフォルト順",
                    )
                    ep_limit_dropdown = gr.Dropdown(
                        label="最大表示件数",
                        choices=["100", "200", "500", "All"],
                        value="200",
                    )
                    ep_search = gr.Textbox(label="検索", placeholder="タスク名・trial番号など")

                ep_count_md = gr.Markdown(init_ep_count)
                episodes_table = gr.Dataframe(
                    value=ctrl.filtered_episodes_df[EPISODE_DISPLAY_COLS]
                    if not ctrl.filtered_episodes_df.empty
                    else pd.DataFrame(columns=EPISODE_DISPLAY_COLS),
                    label="エピソード一覧",
                    interactive=False,
                )

                with gr.Row():
                    with gr.Column(scale=5):
                        ep_turn_video_dropdown = gr.Dropdown(
                            label="再生する動画ファイル (Combined / Turn別)",
                            choices=[],
                            value=None,
                            visible=False,
                        )
                        ep_video = gr.Video(label="Rollout Video (.mp4 / .webm)", visible=False)
                        ep_gif = gr.Image(label="Rollout Animation (.gif)", visible=False)
                    with gr.Column(scale=6):
                        ep_info_md = gr.Markdown(
                            "上の表からエピソード行をクリックすると、動画・生成コード・実行ログ・観測画像が表示されます。"
                        )
                        with gr.Tabs():
                            with gr.Tab("生成コード (code.py)"):
                                ep_code_view = gr.Code(
                                    label="code.py",
                                    language="python",
                                    interactive=False,
                                    lines=18,
                                )
                            with gr.Tab("実行サマリー (summary.txt)"):
                                ep_summary_view = gr.Code(
                                    label="summary.txt",
                                    interactive=False,
                                    lines=18,
                                )
                            with gr.Tab("観測画像 (visual_feedback)"):
                                ep_gallery = gr.Gallery(
                                    label="Observation / Visual Feedback Images",
                                    columns=2,
                                    height="auto",
                                )
                            with gr.Tab("メタデータ (JSON)"):
                                ep_meta_json = gr.JSON(label="Episode Metadata", value={})

            with gr.Tab("生ファイル / ログ確認"):
                init_raw_run = init_run_ids[0] if init_run_ids else None
                init_raw_files = ctrl.runs[0].raw_files[:200] if ctrl.runs else []
                init_raw_file = init_raw_files[0] if init_raw_files else None
                init_raw_text = ""
                if init_raw_file and ctrl.datasource is not None:
                    try:
                        init_raw_text = ctrl.datasource.read_text(init_raw_file)
                    except Exception:
                        init_raw_text = ""

                with gr.Row():
                    raw_run_dropdown = gr.Dropdown(
                        label="Run", choices=init_run_ids, value=init_raw_run
                    )
                    raw_file_dropdown = gr.Dropdown(
                        label="ファイル (最大200件表示)",
                        choices=init_raw_files,
                        value=init_raw_file,
                    )
                raw_file_viewer = gr.Code(
                    value=init_raw_text,
                    label="ファイル内容",
                    interactive=False,
                    lines=24,
                )

        # Event wiring: Data source loading
        load_outputs = [
            status_md,
            suite_filter,
            run_multiselect,
            kpi_box,
            run_summary_table,
            overall_bar_plot,
            task_bar_plot,
            task_heatmap_plot,
            pivot_table,
            ep_run_filter,
            ep_suite_filter,
            ep_task_filter,
            episodes_table,
            ep_count_md,
            raw_run_dropdown,
            raw_file_dropdown,
            raw_file_viewer,
        ]
        local_load_evt = load_local_btn.click(
            _load_local, inputs=[local_path_input], outputs=load_outputs
        )
        ssh_load_evt = load_ssh_btn.click(
            _load_ssh,
            inputs=[ssh_host, ssh_port, ssh_user, ssh_remote_path, ssh_key_path, ssh_password],
            outputs=load_outputs,
        )
        stop_local_btn.click(
            ctrl.request_cancel,
            outputs=[status_md],
            cancels=[local_load_evt, ssh_load_evt],
        )
        stop_ssh_btn.click(
            ctrl.request_cancel,
            outputs=[status_md],
            cancels=[local_load_evt, ssh_load_evt],
        )

        # Event wiring: Overview filters
        overview_inputs = [bench_filter, suite_filter, run_multiselect]
        overview_outputs = [
            kpi_box,
            run_summary_table,
            overall_bar_plot,
            task_bar_plot,
            task_heatmap_plot,
            pivot_table,
        ]
        for comp in overview_inputs:
            comp.change(_compute_overview, inputs=overview_inputs, outputs=overview_outputs)

        # Event wiring: Episode browser filters & row selection
        ep_filter_inputs = [
            ep_run_filter,
            ep_bench_filter,
            ep_suite_filter,
            ep_task_filter,
            ep_status_filter,
            ep_sort_dropdown,
            ep_limit_dropdown,
            ep_search,
        ]
        for comp in ep_filter_inputs:
            comp.change(
                _filter_episodes,
                inputs=ep_filter_inputs,
                outputs=[episodes_table, ep_count_md],
            )

        episodes_table.select(
            _on_select_episode,
            outputs=[
                ep_turn_video_dropdown,
                ep_video,
                ep_gif,
                ep_info_md,
                ep_meta_json,
                ep_code_view,
                ep_summary_view,
                ep_gallery,
            ],
        )
        ep_turn_video_dropdown.change(
            _on_turn_video_change,
            inputs=[ep_turn_video_dropdown],
            outputs=[ep_video, ep_gif],
        )

        # Event wiring: Raw file inspector
        raw_run_dropdown.change(
            _on_raw_run_change,
            inputs=[raw_run_dropdown],
            outputs=[raw_file_dropdown, raw_file_viewer],
        )
        raw_file_dropdown.change(
            _on_raw_file_change,
            inputs=[raw_file_dropdown],
            outputs=[raw_file_viewer],
        )

    return demo
