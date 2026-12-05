"""Generate sample robosuite and LIBERO evaluation results for local testing."""

from __future__ import annotations

import argparse
import base64
import csv
import json
from pathlib import Path

# Tiny valid 1x1 GIFs (green for success, red for failure) encoded in base64
GREEN_GIF_B64 = "R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7"
RED_GIF_B64 = "R0lGODlhAQABAIAAAP8AAP///yH5BAAAAAAALAAAAAABAAEAAAICRAEAOw=="


def _write_sample_gif(path: Path, success: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = base64.b64decode(GREEN_GIF_B64 if success else RED_GIF_B64)
    path.write_bytes(data)


def generate_sample_data(output_dir: Path) -> None:
    """Create sample LIBERO and robosuite evaluation directories with metrics and GIFs."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. LIBERO Spatial - Model A (JSON episodes + GIFs)
    libero_a = output_dir / "libero" / "openvla_libero_spatial_50k"
    libero_a.mkdir(parents=True, exist_ok=True)
    libero_tasks = [
        ("pick_up_the_black_bowl_between_the_plate_and_the_ramekin", [True, True, True, False, True]),
        ("pick_up_the_black_bowl_next_to_the_ramekin", [True, True, False, True, True]),
        ("pick_up_the_black_bowl_from_table_center", [True, False, True, True, False]),
    ]
    episodes_a = []
    for task, outcomes in libero_tasks:
        for idx, succ in enumerate(outcomes):
            vid_rel = f"videos/{task}_ep{idx:02d}_{'success' if succ else 'fail'}.gif"
            _write_sample_gif(libero_a / vid_rel, succ)
            episodes_a.append(
                {
                    "task": task,
                    "episode_id": idx,
                    "success": succ,
                    "reward": 1.0 if succ else 0.0,
                    "steps": 135 + idx * 7 if succ else 220,
                    "instruction": task.replace("_", " "),
                    "video_path": vid_rel,
                }
            )
    (libero_a / "eval_results.json").write_text(
        json.dumps(
            {
                "benchmark": "libero",
                "suite": "libero_spatial",
                "model_name": "OpenVLA-7B",
                "checkpoint": "ckpt-50k",
                "episodes": episodes_a,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # 2. LIBERO Spatial - Model B (CSV + GIFs)
    libero_b = output_dir / "libero" / "diffusion_policy_libero_spatial_100k"
    libero_b.mkdir(parents=True, exist_ok=True)
    outcomes_b = {
        "pick_up_the_black_bowl_between_the_plate_and_the_ramekin": [True, True, True, True, True],
        "pick_up_the_black_bowl_next_to_the_ramekin": [True, True, True, False, True],
        "pick_up_the_black_bowl_from_table_center": [True, True, False, True, True],
    }
    with (libero_b / "episodes.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(
            fp,
            fieldnames=["task", "episode_id", "success", "reward", "steps", "video_path", "instruction"],
        )
        writer.writeheader()
        for task, outcomes in outcomes_b.items():
            for idx, succ in enumerate(outcomes):
                vid_rel = f"videos/{task}_ep{idx:02d}_{'success' if succ else 'fail'}.gif"
                _write_sample_gif(libero_b / vid_rel, succ)
                writer.writerow(
                    {
                        "task": task,
                        "episode_id": idx,
                        "success": succ,
                        "reward": 1.0 if succ else 0.0,
                        "steps": 120 + idx * 5 if succ else 220,
                        "video_path": vid_rel,
                        "instruction": task.replace("_", " "),
                    }
                )

    # 3. robosuite - BC-RNN (JSON + TXT log + GIFs)
    robo_a = output_dir / "robosuite" / "bc_rnn_ckpt200"
    robo_a.mkdir(parents=True, exist_ok=True)
    robo_tasks_a = {
        "Lift": [True, True, True, True, False],
        "Can": [True, False, True, False, True],
        "Square": [False, True, False, False, True],
    }
    robo_eps_a = []
    log_lines = ["=== robosuite evaluation log ==="]
    for task, outcomes in robo_tasks_a.items():
        for idx, succ in enumerate(outcomes):
            vid_rel = f"videos/{task}/ep_{idx:03d}_{'success' if succ else 'fail'}.gif"
            _write_sample_gif(robo_a / vid_rel, succ)
            reward = 1.0 if succ else 0.25
            steps = 95 + idx * 8 if succ else 200
            robo_eps_a.append(
                {
                    "task": task,
                    "episode_id": idx,
                    "success": succ,
                    "reward": reward,
                    "steps": steps,
                    "video_path": vid_rel,
                }
            )
            log_lines.append(f"Task: {task} | Episode {idx} | success={succ} | reward={reward} | steps={steps}")
    (robo_a / "metrics.json").write_text(
        json.dumps(
            {
                "benchmark": "robosuite",
                "model_name": "BC-RNN",
                "checkpoint": "epoch-200",
                "episodes": robo_eps_a,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (robo_a / "eval.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    # 4. robosuite - Diffusion Policy (Task-summary JSON)
    robo_b = output_dir / "robosuite" / "diffusion_policy_ckpt200"
    robo_b.mkdir(parents=True, exist_ok=True)
    (robo_b / "summary.json").write_text(
        json.dumps(
            {
                "benchmark": "robosuite",
                "model_name": "DiffusionPolicy",
                "checkpoint": "epoch-200",
                "tasks": {
                    "Lift": {"success_rate": 1.0, "num_episodes": 20, "num_successes": 20, "avg_reward": 1.0, "avg_steps": 88.5},
                    "Can": {"success_rate": 0.9, "num_episodes": 20, "num_successes": 18, "avg_reward": 0.92, "avg_steps": 112.0},
                    "Square": {"success_rate": 0.75, "num_episodes": 20, "num_successes": 15, "avg_reward": 0.78, "avg_steps": 145.2},
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate sample robosuite & LIBERO eval data.")
    parser.add_argument("--output", type=Path, default=Path("sample_data"), help="Output directory")
    args = parser.parse_args()
    generate_sample_data(args.output)
    print(f"Sample evaluation data generated at: {args.output.resolve()}")


if __name__ == "__main__":
    main()
