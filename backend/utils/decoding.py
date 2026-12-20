# utils/decoding.py
"""Optional GPU video decoding (NVDEC / Quick Sync) with an OpenCV fallback."""

import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

from config import VIDEO_DECODER
from utils.ffmpeg_utils import ffmpeg_setup
from utils.frames import target_size

# Decode AND downscale on the GPU, then copy only the small frame to the CPU
DECODE_PIPELINES = {
    "qsv": (["-hwaccel", "qsv", "-hwaccel_output_format", "qsv"],
            "vpp_qsv=w={w}:h={h}:format=nv12,hwdownload,format=nv12"),
    "nvdec": (["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"],
              "scale_cuda=w={w}:h={h}:format=nv12,hwdownload,format=nv12"),
}


class GPUReader:
    """Reads frames from ffmpeg, with the same read()/release() as cv2.VideoCapture.
    Raises RuntimeError if the GPU cannot decode this particular file.

    frame_interval > 1: ffmpeg itself drops every frame except frames 0, N, 2N, ... BEFORE the
    GPU scale and the copy to the CPU, so skipped frames never cross the pipe. read() then
    returns only those frames and `frame_step` tells the caller how far each read advances
    in source-frame numbers."""

    def __init__(self, path: Path, width: int, height: int, backend: str, frame_interval: int = 1):
        ffmpeg, _ = ffmpeg_setup()
        hw_args, hw_filter = DECODE_PIPELINES[backend]
        self.width, self.height = width, height
        self.frame_step = max(1, int(frame_interval))

        vf = hw_filter.format(w=width, h=height)
        if self.frame_step > 1:
            # (the backslash escapes the comma inside the select expression)
            vf = f"select='not(mod(n\\,{self.frame_step}))'," + vf

        cmd = [
            ffmpeg, "-nostdin", "-loglevel", "error",
            *hw_args,
            "-i", str(path), "-map", "0:v:0",
            "-vf", vf,
            "-fps_mode", "passthrough",        # no duplicated / dropped frames beyond the select above
            "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
        ]
        self.log = tempfile.TemporaryFile()
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=self.log)

        self.first = self._next()              # proves the GPU path really works
        if self.first is None:
            self.proc.wait()
            self.log.seek(0)
            lines = self.log.read().decode(errors="replace").strip().splitlines()
            self.release()
            raise RuntimeError(lines[0] if lines else "no frames decoded")

    def _next(self):
        buffer = bytearray(self.width * self.height * 3)
        if self.proc.stdout.readinto(buffer) < len(buffer):
            return None
        return np.frombuffer(buffer, np.uint8).reshape(self.height, self.width, 3)

    def read(self):
        if self.first is not None:
            frame, self.first = self.first, None
        else:
            frame = self._next()
        return frame is not None, frame

    def release(self):
        self.proc.kill()
        self.proc.wait()
        self.proc.stdout.close()
        self.log.close()


def open_frame_source(path: Path, cap, width: int, height: int, frame_interval: int = 1):
    """GPU decoding if possible, otherwise the OpenCV capture that is already open.

    frame_interval is only used by the analysis pass (it needs every N-th frame). The export
    needs every frame and leaves it at 1. A source that handles the interval itself has a
    `frame_step` attribute equal to the interval; the OpenCV capture has none, so the caller
    skips frames with grab()."""
    if VIDEO_DECODER == "opencv":
        print("Decoding: CPU (OpenCV)")
        return cap

    backends = ["nvdec", "qsv"] if VIDEO_DECODER == "auto" else [VIDEO_DECODER]
    try:
        if cap.get(cv2.CAP_PROP_ORIENTATION_META):
            raise RuntimeError("video has a rotation tag, which OpenCV handles")
        w, h = target_size(width, height)
        reasons = []
        for backend in backends:
            try:
                source = GPUReader(path, w - w % 2, h - h % 2, backend, frame_interval)
                extra = f", every {frame_interval}th frame only" if frame_interval > 1 else ""
                print(f"Decoding: GPU ({backend}{extra})")
                return source
            except RuntimeError as exc:
                reasons.append(f"{backend}: {exc}")
        raise RuntimeError("; ".join(reasons))
    except RuntimeError as exc:
        if VIDEO_DECODER != "auto":
            raise
        print(f"Decoding: CPU (OpenCV) - GPU decode unavailable: {exc}")
        return cap