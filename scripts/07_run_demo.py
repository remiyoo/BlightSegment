#!/usr/bin/env python3
"""Launch the local Gradio inference demo."""

from __future__ import annotations

import argparse
from pathlib import Path

from app.gradio_app import build_demo


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    build_demo(args.checkpoint).launch(server_name="127.0.0.1")


if __name__ == "__main__":
    main()
