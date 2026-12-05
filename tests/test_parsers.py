"""Tests for robosuite and LIBERO parsers."""

from __future__ import annotations

import json
from pathlib import Path

from eval_viewer.datasource import LocalDataSource
from eval_viewer.models import BenchmarkType
from eval_viewer.parsers import discover_runs, find_unextracted_archives


def test_parse_libero_and_robosuite_runs(tmp_path: Path) -> None:
    # LIBERO run with JSON + video
    libero_dir = tmp_path / "libero" / "openvla_libero_spatial"
    (libero_dir / "videos").mkdir(parents=True)
    (libero_dir / "videos" / "task1_ep0_success.mp4").write_bytes(b"fake-mp4")
    (libero_dir / "eval.json").write_text(
        json.dumps(
            {
                "benchmark": "libero",
                "suite": "libero_spatial",
                "model_name": "OpenVLA",
                "episodes": [
                    {"task": "task1", "episode_id": 0, "success": True, "reward": 1.0, "steps": 120, "video_path": "videos/task1_ep0_success.mp4"},
                    {"task": "task1", "episode_id": 1, "success": False, "reward": 0.0, "steps": 200},
                ],
            }
        ),
        encoding="utf-8",
    )

    # robosuite run with TXT log
    robo_dir = tmp_path / "robosuite" / "bc_rnn_lift"
    robo_dir.mkdir(parents=True)
    (robo_dir / "eval.log").write_text(
        "Task: Lift | Episode 0 | success=True | reward=1.0 | steps=90\n"
        "Task: Lift | Episode 1 | success=False | reward=0.2 | steps=200\n",
        encoding="utf-8",
    )

    ds = LocalDataSource(tmp_path)
    runs = discover_runs(ds)
    assert len(runs) == 2

    by_bench = {r.benchmark: r for r in runs}
    assert BenchmarkType.LIBERO in by_bench
    assert BenchmarkType.ROBOSUITE in by_bench

    lib_run = by_bench[BenchmarkType.LIBERO]
    assert lib_run.suite == "libero_spatial"
    assert lib_run.overall_success_rate == 0.5
    assert lib_run.episodes[0].video_path == "libero/openvla_libero_spatial/videos/task1_ep0_success.mp4"

    robo_run = by_bench[BenchmarkType.ROBOSUITE]
    assert robo_run.overall_success_rate == 0.5
    assert len(robo_run.episodes) == 2


def test_parse_video_only_run(tmp_path: Path) -> None:
    run_dir = tmp_path / "libero_object_rollouts"
    run_dir.mkdir()
    (run_dir / "2026_05_01--episode=1--success=True--task=pick_up_milk.mp4").write_bytes(b"mp4")
    (run_dir / "2026_05_01--episode=2--success=False--task=pick_up_milk.mp4").write_bytes(b"mp4")

    ds = LocalDataSource(tmp_path)
    runs = discover_runs(ds)
    assert len(runs) == 1
    assert runs[0].benchmark == BenchmarkType.LIBERO
    assert runs[0].suite == "libero_object"
    assert runs[0].overall_success_rate == 0.5


def test_parse_deeply_nested_runs(tmp_path: Path) -> None:
    # Nested 4 levels deep: date/exp/suite/ckpt/
    deep_a = tmp_path / "2026-12-03" / "exp_v1" / "libero_spatial" / "ckpt_50k"
    (deep_a / "videos").mkdir(parents=True)
    (deep_a / "videos" / "task_a--ep=1--success=True.mp4").write_bytes(b"mp4")
    (deep_a / "metrics.json").write_text(
        json.dumps({"tasks": {"task_a": {"success_rate": 1.0, "num_episodes": 1}}}),
        encoding="utf-8",
    )

    deep_b = tmp_path / "2026-12-03" / "exp_v1" / "robosuite" / "ckpt_100k"
    deep_b.mkdir(parents=True)
    (deep_b / "Lift_ep001_fail.gif").write_bytes(b"gif")

    ds = LocalDataSource(tmp_path)
    runs = discover_runs(ds)
    assert len(runs) == 2
    run_ids = {r.run_id for r in runs}
    assert "2026-12-03/exp_v1/libero_spatial/ckpt_50k" in run_ids
    assert "2026-12-03/exp_v1/robosuite/ckpt_100k" in run_ids
    for r in runs:
        assert len(r.episodes) == 1
        assert r.episodes[0].video_path is not None


def test_parse_capx_segmented_libero_and_robosuite(tmp_path: Path) -> None:
    # Unextracted archive at root should be reported
    (tmp_path / "part2-of-3.tar.zst").write_bytes(b"zst")

    # Segment 1: LIBERO task with retry folders for trial 543
    seg1 = tmp_path / "part1" / "seg_libero_spatial_next_to_ramekin_541" / "outputs" / "gemma" / "libero_spatial_next_to_ramekin"
    (seg1 / "aaa_done_flag").mkdir(parents=True)
    (seg1 / "turn_timings").mkdir(parents=True)
    (seg1 / "summaries.txt").write_text("Model: google/gemma-4-31B-it\n", encoding="utf-8")

    # Note: in CaP-X turn_timings, "success" is code_gen_success, NOT task_completed!
    (seg1 / "turn_timings" / "trial_542.json").write_text(
        json.dumps({"trial": 542, "reward": 0.0, "success": True, "trial_s": 60.0, "num_regenerations": 1, "turns": [{"frames": 180}]}),
        encoding="utf-8",
    )
    (seg1 / "turn_timings" / "trial_543.json").write_text(
        json.dumps({"trial": 543, "reward": 1.0, "success": True, "trial_s": 90.0, "num_regenerations": 1, "turns": [{"frames": 100}, {"frames": 50}]}),
        encoding="utf-8",
    )

    t542 = seg1 / "trial_542_sandboxrc_0_reward_0.000_taskcompleted_0"
    t542.mkdir()
    (t542 / "video_combined.mp4").write_bytes(b"mp4")
    (t542 / "all_responses.json").write_text(json.dumps([{"code_blocks": ["print(1)"]}]), encoding="utf-8")

    # Intermediate failed attempt (no video_combined.mp4) vs final succeeded attempt
    t543_attempt1 = seg1 / "trial_543_sandboxrc_1_reward_0.000_taskcompleted_0"
    t543_attempt1.mkdir()
    (t543_attempt1 / "code.py").write_text("bad()", encoding="utf-8")

    t543_final = seg1 / "trial_543_sandboxrc_0_reward_1.000_taskcompleted_1"
    t543_final.mkdir()
    (t543_final / "video_combined.mp4").write_bytes(b"mp4-combined")
    (t543_final / "video_turn_00.mp4").write_bytes(b"mp4-t0")
    (t543_final / "visual_feedback_00.png").write_bytes(b"png")
    (t543_final / "code.py").write_text("good()", encoding="utf-8")
    (t543_final / "summary.txt").write_text("Reward: 1.0\nTask Completed: True\n", encoding="utf-8")

    # Segment 2: robosuite cube_lifting task for the same model
    seg2 = tmp_path / "part1" / "seg_cube_lifting_101" / "outputs" / "gemma" / "cube_lifting"
    t101 = seg2 / "trial_101_sandboxrc_0_reward_1.000_taskcompleted_1"
    t101.mkdir(parents=True)
    (t101 / "video_combined.mp4").write_bytes(b"mp4")
    (seg2 / "summaries.txt").write_text("Model: google/gemma-4-31B-it\n", encoding="utf-8")

    ds = LocalDataSource(tmp_path)
    assert find_unextracted_archives(ds) == ["part2-of-3.tar.zst"]

    runs = discover_runs(ds)
    assert len(runs) == 2
    by_bench = {r.benchmark: r for r in runs}
    lib_run = by_bench[BenchmarkType.LIBERO]
    robo_run = by_bench[BenchmarkType.ROBOSUITE]

    assert len(lib_run.episodes) == 2
    assert lib_run.overall_success_rate == 0.5
    ep543 = next(e for e in lib_run.episodes if e.episode_id == "trial_543")
    assert ep543.success is True
    assert ep543.steps == 150
    assert ep543.video_path is not None and ep543.video_path.endswith("video_combined.mp4")
    assert len(ep543.turn_videos) == 2
    assert len(ep543.feedback_images) == 1
    assert ep543.code_path is not None

    assert len(robo_run.episodes) == 1
    assert robo_run.episodes[0].task == "cube_lifting"
    assert robo_run.overall_success_rate == 1.0
