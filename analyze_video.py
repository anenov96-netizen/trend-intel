"""Thin CLI entry point for local video analysis MVP."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.video_analyzer.analysis import analyze_video_for_report
from src.video_analyzer.report_writer import write_markdown_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze one local short-form .mp4 and generate a Markdown report."
    )
    parser.add_argument("video_path", help="Path to local .mp4 file, e.g. videos/example.mp4")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    video_path = Path(args.video_path)

    result = analyze_video_for_report(video_path)
    output_path = write_markdown_report(result)

    print(f"Report created: {output_path}")

    if not result.file_exists:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
