from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image


def gifs_to_avi(
    directory: str | Path,
    output: str | Path,
    *,
    pattern: str = "rho_f1_y_0*.gif",
    frame_rate: int = 50,
    ffmpeg: str = "ffmpeg",
) -> Path:
    """Port make_video.m, using the first frame from each GIF and MJPEG AVI."""
    folder = Path(directory)
    files = sorted(folder.glob(pattern), key=lambda path: path.name)
    if not files:
        raise FileNotFoundError(f"no GIF files matching {pattern!r} in {folder}")
    if frame_rate < 1:
        raise ValueError("frame_rate must be positive")
    executable = shutil.which(ffmpeg)
    if executable is None:
        raise FileNotFoundError(f"ffmpeg executable not found: {ffmpeg}")

    target = Path(output).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="porousmedia-frames-") as temp_name:
        temp = Path(temp_name)
        for index, source in enumerate(files):
            with Image.open(source) as image:
                image.seek(0)
                frame = image.convert("RGB")
                frame.save(temp / f"frame_{index:06d}.png")
        command = [
            executable,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostats",
            "-framerate",
            str(frame_rate),
            "-i",
            str(temp / "frame_%06d.png"),
            "-an",
            "-c:v",
            "mjpeg",
            "-q:v",
            "3",
            str(target),
        ]
        subprocess.run(command, check=True, text=True)
    return target
