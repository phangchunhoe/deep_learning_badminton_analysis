# utils/ffmpeg_utils.py
"""ffmpeg discovery, encoder selection and the H.264 video writer."""

import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np

from config import VIDEO_ENCODER, MAX_OUTPUT_WIDTH


def find_ffmpeg():
    """System ffmpeg if present, otherwise the one bundled with imageio-ffmpeg
    (pip install imageio-ffmpeg)."""
    path = shutil.which("ffmpeg")
    if path:
        return path
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return None


# Software, Intel Quick Sync and NVIDIA NVENC encoders
ENCODER_ARGS = {
    "libx264": ["-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p"],
    "h264_qsv": ["-c:v", "h264_qsv", "-preset", "veryfast",
                 "-global_quality", "23", "-pix_fmt", "nv12"],
    "h264_nvenc": ["-c:v", "h264_nvenc", "-preset", "p4",
                   "-rc", "vbr", "-cq", "23", "-pix_fmt", "yuv420p"],
}


def encoder_works(ffmpeg, name):
    """An encoder can be listed by ffmpeg yet fail without the right hardware or
    driver, so encode a few blank frames to be sure."""
    cmd = [ffmpeg, "-loglevel", "error", "-f", "lavfi",
           "-i", "color=size=640x360:rate=30", "-frames:v", "5",
           *ENCODER_ARGS[name], "-f", "null", "-"]
    try:
        return subprocess.run(cmd, capture_output=True, timeout=20).returncode == 0
    except subprocess.TimeoutExpired:
        return False


@lru_cache(maxsize=1)
def ffmpeg_setup():
    """Locate ffmpeg and choose the encoder (done once)."""
    ffmpeg = find_ffmpeg()
    if ffmpeg is None:
        raise RuntimeError("ffmpeg not found. Install it or run: pip install imageio-ffmpeg")

    if VIDEO_ENCODER == "auto":
        encoder = next((n for n in ("h264_nvenc", "h264_qsv") if encoder_works(ffmpeg, n)),
                       "libx264")
    else:
        encoder = VIDEO_ENCODER
        if not encoder_works(ffmpeg, encoder):
            raise RuntimeError(f"ffmpeg encoder '{encoder}' does not work on this machine")

    print(f"Video encoder: {encoder}")
    return ffmpeg, encoder


class FFmpegWriter:
    """Pipes raw frames straight into ffmpeg, which writes a browser-ready H.264 MP4.
    This replaces the old 'write mp4v, then re-encode' two-step."""

    def __init__(self, path: Path, width: int, height: int, fps: float):
        ffmpeg, encoder = ffmpeg_setup()

        if MAX_OUTPUT_WIDTH:
            # Shrink big videos (never enlarge); keep both sides even, as H.264 requires
            video_filter = f"scale='trunc(min({MAX_OUTPUT_WIDTH},iw)/2)*2':-2"
        else:
            video_filter = "scale=trunc(iw/2)*2:trunc(ih/2)*2"

        cmd = [
            ffmpeg, "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{width}x{height}", "-r", f"{fps}",
            "-i", "pipe:0",
            "-vf", video_filter,
            *ENCODER_ARGS[encoder],
            "-movflags", "+faststart",
            str(path),
        ]
        # stderr goes to a file: an unread pipe could fill up and freeze ffmpeg
        self.log = tempfile.TemporaryFile()
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=self.log)

    def write(self, frame):
        self.proc.stdin.write(np.ascontiguousarray(frame).data)

    def close(self):
        """Finish the file. Returns None on success, otherwise ffmpeg's error text."""
        try:
            self.proc.stdin.close()
        except OSError:
            pass   # ffmpeg already exited; the return code below reports it
        code = self.proc.wait()
        self.log.seek(0)
        message = self.log.read().decode(errors="replace").strip()
        self.log.close()
        return None if code == 0 else (message or f"ffmpeg exited with code {code}")