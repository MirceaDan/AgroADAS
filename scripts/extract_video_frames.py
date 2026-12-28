#!/usr/bin/env python3
"""
Extract every frame from every MP4 in datasets/unlabeled using FFmpeg.

Expected project layout:
    D:/AgroADAS/
        datasets/
            unlabeled/*.mp4
            labeled/

FFmpeg must be installed and available on PATH, or pass --ffmpeg with its full path.
Each input video gets its own filename prefix to avoid collisions.
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


def find_ffmpeg(explicit_path: str | None) -> str:
    if explicit_path:
        candidate = Path(explicit_path)
        if candidate.is_file():
            return str(candidate)
        found = shutil.which(explicit_path)
        if found:
            return found
        raise FileNotFoundError(
            f"FFmpeg was not found at '{explicit_path}' and it is not on PATH."
        )

    found = shutil.which("ffmpeg")
    if found:
        return found

    raise FileNotFoundError(
        "FFmpeg was not found on PATH. Activate the Conda environment that contains "
        "FFmpeg, or pass --ffmpeg with the full path to ffmpeg.exe."
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Extract every frame from MP4 videos using FFmpeg."
    )
    parser.add_argument(
        "--input-dir",
        default="datasets/unlabeled",
        help="Folder containing MP4 files (default: datasets/unlabeled)",
    )
    parser.add_argument(
        "--output-dir",
        default="datasets/labeled",
        help="Folder for extracted JPG frames (default: datasets/labeled)",
    )
    parser.add_argument(
        "--ffmpeg",
        default=None,
        help="Path to ffmpeg.exe, if it is not available on PATH",
    )
    parser.add_argument(
        "--quality",
        type=int,
        default=2,
        choices=range(2, 32),
        metavar="2-31",
        help="JPEG quality: 2 is high quality, 31 is low quality (default: 2)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow FFmpeg to overwrite existing frame files",
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    if not input_dir.is_dir():
        print(f"ERROR: Input directory does not exist: {input_dir}", file=sys.stderr)
        return 2

    videos = sorted(
        p for p in input_dir.iterdir()
        if p.is_file() and p.suffix.lower() == ".mp4"
    )
    if not videos:
        print(f"No MP4 files found in: {input_dir}")
        return 0

    try:
        ffmpeg = find_ffmpeg(args.ffmpeg)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"FFmpeg: {ffmpeg}")
    print(f"Input:  {input_dir.resolve()}")
    print(f"Output: {output_dir.resolve()}")
    print(f"Videos found: {len(videos)}")

    failures = 0
    for index, video in enumerate(videos, start=1):
        output_pattern = output_dir / f"{video.stem}_frame_%06d.jpg"
        command = [
            ffmpeg,
            "-hide_banner",
            "-loglevel", "error",
        ]

        if args.overwrite:
            command.append("-y")
        else:
            command.append("-n")

        command.extend([
            "-i", str(video),
            "-map", "0:v:0",
            "-q:v", str(args.quality),
            str(output_pattern),
        ])

        print(f"[{index}/{len(videos)}] Extracting: {video.name}")
        try:
            result = subprocess.run(command, check=False)
        except OSError as exc:
            print(f"  ERROR: Could not start FFmpeg: {exc}", file=sys.stderr)
            failures += 1
            continue

        if result.returncode == 0:
            print("  Done.")
        else:
            failures += 1
            if not args.overwrite and any(
                output_dir.glob(f"{video.stem}_frame_*.jpg")
            ):
                print(
                    "  FFmpeg did not finish successfully. Existing output may have "
                    "caused a no-overwrite conflict; use --overwrite to replace it.",
                    file=sys.stderr,
                )
            else:
                print(
                    f"  ERROR: FFmpeg exited with code {result.returncode}.",
                    file=sys.stderr,
                )

    print(f"\nFinished. Videos: {len(videos)}; failures: {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
