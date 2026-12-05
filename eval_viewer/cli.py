"""CLI entrypoint for launching the local Gradio eval viewer."""

from __future__ import annotations

import argparse
import logging
import tempfile
from pathlib import Path

import gradio as gr

from eval_viewer.app import create_app


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    parser = argparse.ArgumentParser(
        description="Launch the local Gradio viewer for robosuite & LIBERO evaluation results."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Optional initial local directory containing evaluation results.",
    )
    parser.add_argument(
        "--allow-path",
        type=Path,
        action="append",
        default=[],
        help="Additional local directory paths Gradio is allowed to serve media files from.",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Host interface to bind (default: 127.0.0.1 for local-only access).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=7860,
        help="Port number to serve Gradio on (default: 7860).",
    )
    parser.add_argument(
        "--inbrowser",
        action="store_true",
        help="Automatically open the viewer in the default browser.",
    )
    args = parser.parse_args()

    ssh_cache_dir = Path(tempfile.gettempdir()) / "eval_viewer_ssh_cache"
    ssh_cache_dir.mkdir(parents=True, exist_ok=True)
    allowed_paths = [
        str(Path.cwd().resolve()),
        str(Path.home().resolve()),
        str(ssh_cache_dir.resolve()),
    ]
    if args.root:
        allowed_paths.append(str(args.root.expanduser().resolve()))
    for extra in args.allow_path:
        allowed_paths.append(str(extra.expanduser().resolve()))

    app = create_app(initial_root=args.root)
    app.launch(
        server_name=args.host,
        server_port=args.port,
        inbrowser=args.inbrowser,
        allowed_paths=allowed_paths,
        theme=gr.themes.Soft(),
    )


if __name__ == "__main__":
    main()
