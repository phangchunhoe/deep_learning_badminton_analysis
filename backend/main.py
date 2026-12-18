import queue
import shutil
import subprocess
import tempfile
import threading
import time
import traceback
import uuid
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import uvicorn
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask
from ultralytics import YOLO

from config import (
    MODEL_PATH,
    UPLOAD_DIR,
    RESULT_DIR,
    CONFIDENCE,
    VIDEO_ENCODER,
    VIDEO_DECODER,
    MAX_OUTPUT_WIDTH,
    DEVICE,
    IMG_SIZE,
    MAX_DET,
    ANALYSIS_FPS,
    DOWNSCALE_SHORT_SIDE,
    MAX_BAD_READS,
    EOF_TOLERANCE,
    KEEP_RESULTS,
    HOST,
    PORT,
    OPENVINO_MODEL_PATH,
    NVIDIA_BATCH_SIZE,
    USE_TENSORRT,
    TENSORRT_ENGINE_PATH,
)

# All tunable settings live in config.yaml (loaded by config.py).

QUEUE_SIZE = 8              # frames buffered between stages (limits memory use)
MAX_PENDING_FRAMES = 48     # most frames held back while a detection batch fills up
REPEAT = "repeat"           # "write the previous frame again" (used for unreadable frames)
END = None                  # no more frames


# ---------------------------------------------------------------- hardware + model

# NVIDIA GPU  -> PyTorch model (or a TensorRT engine if one was exported), batched detection
# Intel GPU   -> OpenVINO model, one frame per detection call (unchanged behaviour)
# Neither     -> PyTorch model on the CPU, one frame per detection call

def intel_gpus():
    """{'GPU.0': 'Intel(R) Arc(TM) ... (dGPU)', ...}; empty if OpenVINO is missing or sees none."""
    try:
        import openvino
    except ImportError:
        return {}
    core = openvino.Core()
    return {d: core.get_property(d, "FULL_DEVICE_NAME")
            for d in core.available_devices if d.startswith("GPU")}


def nvidia_model():
    """The TensorRT engine if one was exported for this batch size and image size,
    otherwise the plain PyTorch model."""
    if not USE_TENSORRT:
        return MODEL_PATH
    if TENSORRT_ENGINE_PATH.is_file():
        return TENSORRT_ENGINE_PATH
    print(f"TensorRT: '{TENSORRT_ENGINE_PATH.name}' not found, using the PyTorch model. "
          f"Run export_tensorrt.py for a speed-up.")
    return MODEL_PATH


@lru_cache(maxsize=1)
def select_backend():
    """Detect the hardware first, then pick the model format that suits it.
    Returns (model_path, device). Priority: NVIDIA (CUDA) > Intel GPU (OpenVINO) > CPU."""

    # 1. NVIDIA (automatic, or chosen explicitly with device: cuda / cuda:0 ...)
    if DEVICE.startswith("cuda") or (DEVICE == "auto" and torch.cuda.is_available()):
        device = "cuda:0" if DEVICE == "auto" else DEVICE
        if DEVICE == "auto":
            print(f"Detection: NVIDIA {torch.cuda.get_device_name(0)} (CUDA)")
        else:
            print(f"Detection: {DEVICE}")
        return nvidia_model(), device

    # An explicit non-Intel device in config.yaml wins (cpu, ...)
    if DEVICE != "auto" and not DEVICE.startswith("xpu"):
        print(f"Detection: {DEVICE}")
        return MODEL_PATH, DEVICE

    if DEVICE == "auto" and shutil.which("nvidia-smi"):
        print("WARNING: NVIDIA GPU found, but this PyTorch build has no CUDA support. "
              "Install the CUDA build of torch to use it.")

    # 2. Intel GPU
    gpus = intel_gpus()
    if DEVICE == "auto":
        if not gpus:
            print("Detection: CPU (no NVIDIA or Intel GPU found)")
            return MODEL_PATH, "cpu"
        # With several Intel GPUs, prefer a discrete card, then anything called Arc
        name = max(gpus, key=lambda d: ("dGPU" in gpus[d], "Arc" in gpus[d]))
    else:
        index = DEVICE.partition(":")[2]
        name = f"GPU.{index}" if index else "GPU"
        if name == "GPU" and "GPU.0" in gpus:
            name = "GPU.0"
        if name not in gpus:
            raise RuntimeError(f"device '{DEVICE}' needs a visible Intel GPU. "
                               f"GPUs found: {gpus or 'none'}")

    if not OPENVINO_MODEL_PATH.is_dir():
        if DEVICE == "auto":
            print(f"Detection: CPU (Intel GPU found, but '{OPENVINO_MODEL_PATH.name}' is "
                  f"missing - run export_openvino.py)")
            return MODEL_PATH, "cpu"
        raise RuntimeError(f"'{OPENVINO_MODEL_PATH}' not found - run export_openvino.py")

    print(f"Detection: Intel {name} ({gpus[name]})")
    index = name.partition(".")[2]
    return OPENVINO_MODEL_PATH, (f"xpu:{index}" if index else "xpu")


def load_model():
    """Load the model that suits the hardware. A TensorRT engine is test-run first, because
    it can fail to load (different GPU or TensorRT version); then the .pt is used instead."""
    path, device = select_backend()
    loaded = YOLO(str(path))
    if path.suffix == ".engine":
        try:
            blank = np.zeros((360, 640, 3), np.uint8)
            loaded.predict([blank] * NVIDIA_BATCH_SIZE, imgsz=IMG_SIZE, device=device,
                           half=True, verbose=False)
            print(f"TensorRT: using {path.name}")
        except Exception as exc:
            print(f"WARNING: the TensorRT engine could not be used "
                  f"({type(exc).__name__}: {exc}). Re-run export_tensorrt.py on this "
                  f"machine. Using the PyTorch model instead.")
            path = MODEL_PATH
            loaded = YOLO(str(path))
    return loaded, path, device


# Load the trained model once, in the format that matches the hardware. The lock
# stops two requests from using the same predictor at the same time
# (YOLO predictors are not thread-safe).
model, model_file, run_device = load_model()
inference_lock = threading.Lock()

use_half = run_device.startswith("cuda")                 # FP16 on NVIDIA; OpenVINO manages its own precision
batching = run_device.startswith("cuda")                 # batched detection is NVIDIA-only
batch_size = NVIDIA_BATCH_SIZE if batching else 1        # detection frames per predict call
engine_batch = NVIDIA_BATCH_SIZE if model_file.suffix == ".engine" else 0   # a TensorRT engine has a fixed batch
print(f"Detection batch size: {batch_size}")


def predict_frames(frames):
    """Detect on a list of frames. Returns one result per frame, in the same order."""
    with inference_lock:
        if not batching:
            # Intel / CPU: one frame at a time, exactly as before
            return [model.predict(
                        frame,
                        conf=CONFIDENCE,
                        imgsz=IMG_SIZE,
                        max_det=MAX_DET,
                        device=run_device,
                        half=use_half,
                        verbose=False,
                    )[0] for frame in frames]

        count = len(frames)
        batch = list(frames)
        if engine_batch and count < engine_batch:
            # A TensorRT engine only accepts its exact batch size, so pad with copies
            # of the last frame and throw the extra results away
            batch += [frames[-1]] * (engine_batch - count)

        results = model.predict(
            batch,
            conf=CONFIDENCE,
            imgsz=IMG_SIZE,
            max_det=MAX_DET,
            device=run_device,
            half=use_half,
            verbose=False,
        )
        return list(results[:count])


# ---------------------------------------------------------------- ffmpeg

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


# ---------------------------------------------------------------- GPU decoding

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


# ---------------------------------------------------------------- frames and boxes

def target_size(w, h):
    """Size that makes the shorter side DOWNSCALE_SHORT_SIDE (720 -> "720p").
    Works for landscape and portrait video, never enlarges, keeps sizes even."""
    if not DOWNSCALE_SHORT_SIDE or min(h, w) <= DOWNSCALE_SHORT_SIDE:
        return w, h

    scale = DOWNSCALE_SHORT_SIDE / min(h, w)
    return (max(2, int(round(w * scale / 2)) * 2),
            max(2, int(round(h * scale / 2)) * 2))


def downscale_frame(frame):
    h, w = frame.shape[:2]
    size = target_size(w, h)
    if size == (w, h):
        return frame
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)


def make_overlay(result, height, width):
    """Render a detection result ONCE into a reusable transparent layer.

    Drawing on a black and on a white canvas reveals both the colour and the
    opacity of every drawn pixel, so this works for boxes, labels, masks and
    keypoints alike. Only the drawn pixels are stored."""
    black = result.plot(img=np.zeros((height, width, 3), np.uint8))
    white = result.plot(img=np.full((height, width, 3), 255, np.uint8))

    # How much of the original video shows through: 255 = untouched, 0 = covered
    keep = cv2.subtract(white, black).reshape(-1, 3)
    drawn = np.flatnonzero((keep < 255).any(axis=1))

    return (drawn,
            keep[drawn].astype(np.uint16),
            black.reshape(-1, 3)[drawn].astype(np.uint16))


def apply_overlay(frame, overlay):
    """Blend the cached layer onto a frame (in place), touching only drawn pixels."""
    drawn, keep, colour = overlay
    pixels = frame.reshape(-1, 3)
    blended = (pixels[drawn] * keep + 127) // 255 + colour
    pixels[drawn] = np.minimum(blended, 255)


# ---------------------------------------------------------------- pipeline

def run_pipeline(cap, output_path: Path, fps: float, total_frames: int):
    """Three stages that run at the same time, joined by small queues:

        reader thread -> [queue] -> detection (this thread) -> [queue] -> writer thread
        (uses multithreading)

    On an NVIDIA GPU the detection stage collects `batch_size` frames to analyse and
    detects on them in ONE call; frames after the first waiting one are held back (in
    order) until the batch is done. With batch_size 1 (Intel / CPU) every frame is
    passed on immediately, as before.

    Returns the number of frames written."""
    frame_interval = max(1, round(fps / ANALYSIS_FPS))
    total_detections = (total_frames + frame_interval - 1) // frame_interval
    progress_every = max(1, int(fps))

    # Prepare several frames in advance
    read_queue = queue.Queue(maxsize=QUEUE_SIZE) # retrieve prepared frames
    write_queue = queue.Queue(maxsize=QUEUE_SIZE) # save processed frames while detection continues
    stop = threading.Event()    # set when any stage fails, so no stage waits forever
    errors = []
    stats = {"written": 0, "detections": 0, "bad": 0}
    start_time = time.time()

    # helper methods
    def put(q, item):
        while not stop.is_set():
            try:
                q.put(item, timeout=0.1)
                return True
            except queue.Full:
                pass
        return False

    def get(q):
        while not stop.is_set():
            try:
                return q.get(timeout=0.1)
            except queue.Empty:
                pass
        return END

    # Reader Thread, Resize Video, place frame into read_queue
    def reader():
        try:
            count = 0
            bad_streak = 0
            have_frame = False
            size = None
            while not stop.is_set():
                ret, frame = cap.read()

                if not ret:
                    # cap.read() returns False both at the true end of the video
                    # AND when the decoder hits a bad packet. Tell them apart.
                    if count >= total_frames * EOF_TOLERANCE:
                        break  # genuine end of video

                    bad_streak += 1
                    if not have_frame or bad_streak > MAX_BAD_READS:
                        print(f"ERROR: decoder gave up at frame {count}/{total_frames}. "
                              f"The input video is probably damaged at this point.")
                        break

                    # Repeat the previous frame so the output keeps its duration
                    stats["bad"] += 1
                    item = REPEAT
                else:
                    bad_streak = 0
                    have_frame = True
                    # Downscale BEFORE detection, drawing and writing
                    item = downscale_frame(frame)
                    # ffmpeg needs every raw frame to be the same size
                    if size is None:
                        size = item.shape[:2]
                        print(f"Processing at {size[1]}x{size[0]}")
                    elif item.shape[:2] != size:
                        item = cv2.resize(item, (size[1], size[0]))

                if not put(read_queue, item):
                    return
                count += 1
            put(read_queue, END)
        except Exception as exc:
            errors.append(exc)
            stop.set()

    # Receives frames from write_queue, applies detection overlay and sends them to FFmpeg to create an output video
    def writer():
        out = None
        try:
            last_frame = None
            while True:
                item = get(write_queue)
                if item is END:
                    break

                if item is not REPEAT:
                    frame, overlay = item
                    if overlay is not None:
                        apply_overlay(frame, overlay)
                    last_frame = frame

                if out is None:
                    h, w = last_frame.shape[:2]
                    out = FFmpegWriter(output_path, w, h, fps)
                out.write(last_frame)
                stats["written"] += 1

                done = stats["written"]
                if done % progress_every == 0 or done == total_frames:
                    elapsed = max(time.time() - start_time, 1e-6)
                    speed = done / elapsed
                    remaining = max(total_frames - done, 0) / speed
                    print(
                        f"Progress: {done / total_frames * 100:.1f}% | "
                        f"Detections: {stats['detections']}/{total_detections} | "
                        f"Speed: {speed:.1f} video FPS | "
                        f"Elapsed: {elapsed:.0f}s | Remaining: {remaining:.0f}s"
                    )
        except Exception as exc:
            errors.append(exc)
            stop.set()
        finally:
            if out is not None:
                message = out.close()
                if message:
                    errors.append(RuntimeError(f"ffmpeg failed: {message}"))
                    stop.set()

    threads = [threading.Thread(target=reader, daemon=True),
               threading.Thread(target=writer, daemon=True)]
    for thread in threads:
        thread.start()

    overlay = None    # drawing of the latest detections, reused between detections
    pending = []      # items waiting for a detection batch, kept in order: REPEAT or [frame, needs_detection]
    to_detect = []    # the frames of the current batch that need detection

    def flush():
        """Detect on the collected batch in ONE call, then pass the waiting items on in order.
        Returns False if the pipeline was stopped."""
        nonlocal overlay
        overlays = iter(())
        if to_detect:
            height, width = to_detect[0].shape[:2]
            results = predict_frames(to_detect)
            overlays = iter([make_overlay(result, height, width) for result in results])
            stats["detections"] += len(results)

        released = list(pending)
        pending.clear()
        to_detect.clear()

        for entry in released:
            if entry is REPEAT:
                out_item = REPEAT
            else:
                frame, needs_detection = entry
                if needs_detection:
                    overlay = next(overlays)
                out_item = (frame, overlay)
            if not put(write_queue, out_item):
                return False
        return True

    finished = False
    try:
        index = 0
        ok = True

        # Performs YOLO predictions when necessary
        while True:
            item = get(read_queue)
            if item is END:
                break

            if item is REPEAT:
                entry = REPEAT
            else:
                needs_detection = index % frame_interval == 0   # should this frame be analysed?
                entry = [item, needs_detection]
                if needs_detection:
                    to_detect.append(item)
            index += 1

            if to_detect:
                # A detection is still waiting: keep everything behind it in order
                pending.append(entry)
                if len(to_detect) >= batch_size or len(pending) >= MAX_PENDING_FRAMES:
                    ok = flush()
            else:
                # Nothing is waiting: pass the frame straight on with the latest detections
                ok = put(write_queue, REPEAT if entry is REPEAT else (item, overlay))
            if not ok:
                break

        if ok and pending and not stop.is_set():
            flush()     # the last, possibly smaller, batch
        put(write_queue, END)
        finished = True
    finally:
        if not finished:
            stop.set()          # detection failed: release the other two stages
        for thread in threads:
            thread.join()

    if errors:
        # If ffmpeg died, its own message is more useful than "broken pipe"
        raise next((e for e in errors if "ffmpeg failed" in str(e)), errors[0])

    if stats["bad"]:
        print(f"WARNING: {stats['bad']} unreadable frame(s) were replaced "
              f"by the previous frame.")
    return stats["written"]


# ---------------------------------------------------------------- API

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Warm up at startup so the first request doesn't pay the initialisation cost
    start = time.time()
    ffmpeg_setup()
    select_backend()
    side = DOWNSCALE_SHORT_SIDE or 720
    blank = np.zeros((side, side * 16 // 9, 3), np.uint8)
    predict_frames([blank] * batch_size)   # predict nothing, but warm up the real batch shape
    print(f"Warm-up done in {time.time() - start:.1f}s")
    yield


app = FastAPI(lifespan=lifespan)

# Development setting: allow the React dev server on ANY localhost port
# (Vite moves to 5174 if 5173 is busy, and 127.0.0.1 differs from localhost).
# Tighten this to your real site's origin for production.
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"http://(localhost|127\.0\.0\.1)(:\d+)?",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Truncated"],
)


@app.get("/")
def home():
    return {"message": "Badminton Analysis API is running!"}


@app.post("/analyze")
def analyze_video(video: UploadFile = File(...)):
    # An unhandled exception produces a 500 WITHOUT CORS headers, which the browser
    # reports as a vague "Failed to fetch". Convert it to an HTTPException so the
    # frontend can show the real message.
    try:
        return _analyze(video)
    except HTTPException:
        raise
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}")


def _analyze(video: UploadFile):

    job_id = str(uuid.uuid4())
    input_path = UPLOAD_DIR / f"{job_id}_{Path(video.filename).name}"
    output_path = RESULT_DIR / f"{job_id}_annotated.mp4"

    start_time = time.time()
    cap = None
    source = None
    succeeded = False

    try:
        # Save uploaded video
        with input_path.open("wb") as buffer:
            shutil.copyfileobj(video.file, buffer)
        print(f"Saved upload: {input_path.name} ({input_path.stat().st_size / 1e6:.1f} MB)")

        cap = cv2.VideoCapture(str(input_path))

        # Check the capture opened BEFORE trusting any of its properties
        if not cap.isOpened():
            raise HTTPException(status_code=400, detail="Unable to read uploaded video")

        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if fps <= 0 or width <= 0 or height <= 0 or total_frames <= 0:
            raise HTTPException(status_code=400, detail="Video metadata is invalid")

        print(f"Frames: {total_frames} | FPS: {fps:.2f} | Size: {width}x{height}")

        source = open_frame_source(input_path, cap, width, height)
        written = run_pipeline(source, output_path, fps, total_frames)

        if written == 0 or not output_path.exists() or output_path.stat().st_size < 1024:
            raise HTTPException(status_code=500,
                                detail="No video frames were written to the output file")

        truncated = written < total_frames * EOF_TOLERANCE
        if truncated:
            print(f"WARNING: output is truncated - wrote {written} of {total_frames} frames.")
        succeeded = True

    finally:
        if source is not None and source is not cap:
            source.release()
        if cap is not None:
            cap.release()
        input_path.unlink(missing_ok=True)
        if not succeeded:
            output_path.unlink(missing_ok=True)   # don't leave half-written files

    print(f"Output ready: {output_path} ({output_path.stat().st_size / 1e6:.1f} MB) "
          f"in {time.time() - start_time:.1f}s")

    return FileResponse(
        path=str(output_path),
        media_type="video/mp4",
        filename="annotated_video.mp4",
        headers={"X-Truncated": "true" if truncated else "false"},
        # The browser keeps its own copy as a blob, so delete the file on disk
        background=None if KEEP_RESULTS else BackgroundTask(output_path.unlink, missing_ok=True),
    )


if __name__ == "__main__":
    uvicorn.run("main:app", host=HOST, port=PORT, reload=True)