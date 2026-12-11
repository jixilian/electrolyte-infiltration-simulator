#!/usr/bin/env python3
"""Convert numbered GIF snapshots into one MP4 per snapshot series."""

import argparse
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

try:
    from PIL import Image
except ImportError:
    sys.exit("Pillow is required. Install it with: python3 -m pip install Pillow")


SNAPSHOT_NAME = re.compile(r"^(.*?)(\d+)$")


def positive_fps(value):
    fps = float(value)
    if not math.isfinite(fps) or fps <= 0:
        raise argparse.ArgumentTypeError("FPS must be greater than zero")
    return fps


def find_series(input_dir):
    series = defaultdict(list)
    for path in input_dir.glob("*.gif"):
        match = SNAPSHOT_NAME.fullmatch(path.stem)
        if match:
            name, step = match.groups()
            series[name].append((int(step), path.name, path))

    for snapshots in series.values():
        snapshots.sort(key=lambda item: (item[0], item[1]))
    return series


def select_encoder(ffmpeg):
    result = subprocess.run(
        [ffmpeg, "-hide_banner", "-encoders"],
        capture_output=True,
        text=True,
    )
    if result.returncode:
        details = (result.stdout + result.stderr).strip()
        raise RuntimeError(
            details or f"Could not list FFmpeg encoders (status {result.returncode})"
        )

    available = {
        match.group(1)
        for line in result.stdout.splitlines()
        if (match := re.match(r"\s*[A-Z.]{6}\s+([A-Za-z0-9_]+)\b", line))
    }
    for encoder in ("libx264", "mpeg4"):
        if encoder in available:
            return encoder
    raise RuntimeError(
        "FFmpeg needs either the libx264 or mpeg4 video encoder enabled"
    )


def convert_series(name, snapshots, output_dir, fps, ffmpeg, encoder):
    first_path = snapshots[0][2]
    with Image.open(first_path) as image:
        width, height = image.size

    for _, _, path in snapshots[1:]:
        with Image.open(path) as image:
            if image.size != (width, height):
                raise ValueError(
                    f"Image size mismatch in series {name!r}: {path.name} is "
                    f"{image.width}x{image.height}, expected {width}x{height}"
                )

    output_path = output_dir / f"{name}.mp4"
    temp_file = tempfile.NamedTemporaryFile(
        prefix=f".{name}-", suffix=".mp4", dir=output_dir, delete=False
    )
    temp_path = Path(temp_file.name)
    temp_file.close()
    errors_file = tempfile.TemporaryFile()
    process = None

    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{width}x{height}",
        "-framerate",
        str(fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        encoder,
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(temp_path),
    ]

    try:
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=errors_file)
        try:
            for _, _, path in snapshots:
                with Image.open(path) as image:
                    frame = image.convert("RGB")
                    process.stdin.write(frame.tobytes())
            process.stdin.close()
        except BrokenPipeError as error:
            return_code = process.wait()
            errors_file.seek(0)
            details = errors_file.read().decode("utf-8", errors="replace").strip()
            raise RuntimeError(
                details or f"ffmpeg stopped while encoding (status {return_code})"
            ) from error
        return_code = process.wait()
        if return_code:
            errors_file.seek(0)
            details = errors_file.read().decode("utf-8", errors="replace").strip()
            raise RuntimeError(details or f"ffmpeg exited with status {return_code}")
        os.replace(temp_path, output_path)
    except Exception:
        if process is not None and process.poll() is None:
            process.kill()
            process.wait()
        temp_path.unlink(missing_ok=True)
        raise
    finally:
        errors_file.close()

    print(f"Created {output_path} ({len(snapshots)} frames at {fps:g} fps)")


def main():
    parser = argparse.ArgumentParser(
        description="Convert numbered GIF snapshots into MP4 videos, one per series."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="directory containing the GIFs (default: script directory)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="directory for MP4 files (default: input directory)",
    )
    parser.add_argument(
        "--series",
        help="convert only this filename prefix, e.g. omega",
    )
    parser.add_argument(
        "--fps",
        type=positive_fps,
        default=10,
        help="video frame rate (default: 10)",
    )
    args = parser.parse_args()

    input_dir = args.input_dir.expanduser()
    output_dir = (args.output_dir or input_dir).expanduser()
    if not input_dir.is_dir():
        parser.error(f"input directory does not exist: {input_dir}")

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        parser.error("ffmpeg is required; install it and make sure it is on PATH")

    series = find_series(input_dir)
    if args.series:
        series = {args.series: series[args.series]} if args.series in series else {}
    if not series:
        parser.error("no numbered GIF snapshots found for the requested series")

    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        encoder = select_encoder(ffmpeg)
        print(f"Using FFmpeg encoder: {encoder}")
        for name, snapshots in sorted(series.items()):
            convert_series(name, snapshots, output_dir, args.fps, ffmpeg, encoder)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
