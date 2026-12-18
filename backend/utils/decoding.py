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
    Raises RuntimeError if the GPU cannot decode this particular file."""

    def __init__(self, path: Path, width: int, height: int, backend: str):
        ffmpeg, _ = ffmpeg_setup()
        hw_args, hw_filter = DECODE_PIPELINES[backend]
        self.width, self.height = width, height
        cmd = [
            ffmpeg, "-nostdin", "-loglevel", "error",
            *hw_args,
            "-i", str(path), "-map", "0:v:0",
            "-vf", hw_filter.format(w=width, h=height),
            "-fps_mode", "passthrough",        # one output frame per source frame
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


def open_frame_source(path: Path, cap, width: int, height: int):
    """GPU decoding if possible, otherwise the OpenCV capture that is already open."""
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
                source = GPUReader(path, w - w % 2, h - h % 2, backend)
                print(f"Decoding: GPU ({backend})")
                return source
            except RuntimeError as exc:
                reasons.append(f"{backend}: {exc}")
        raise RuntimeError("; ".join(reasons))
    except RuntimeError as exc:
        if VIDEO_DECODER != "auto":
            raise
        print(f"Decoding: CPU (OpenCV) - GPU decode unavailable: {exc}")
        return cap