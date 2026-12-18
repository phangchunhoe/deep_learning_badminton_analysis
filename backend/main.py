# main.py
"""Badminton Analysis API: FastAPI endpoints only.

All tunable settings live in config.yaml (loaded by config.py). The heavy lifting is in:
    backend.py       hardware detection, model loading, batched detection
    ffmpeg_utils.py  ffmpeg / encoder setup and the H.264 writer
    decoding.py      optional GPU video decoding
    frames.py        resizing and detection overlays
    pipeline.py      reader -> detection -> writer pipeline
    pose_routes.py   /pose_estimation endpoints (court calibration + player tracking)
"""

import shutil
import time
import traceback
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

from utils.backend import batch_size, predict_frames, select_backend
from config import (
    UPLOAD_DIR,
    RESULT_DIR,
    DOWNSCALE_SHORT_SIDE,
    EOF_TOLERANCE,
    KEEP_RESULTS,
    HOST,
    PORT,
)
from utils.decoding import open_frame_source
from utils.ffmpeg_utils import ffmpeg_setup
from utils.pipeline import run_pipeline
from utils.pose_analyzer import load_pose_model
from utils.pose_routes import router as pose_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Warm up at startup so the first request doesn't pay the initialisation cost
    start = time.time()
    ffmpeg_setup()
    select_backend()
    side = DOWNSCALE_SHORT_SIDE or 720
    blank = np.zeros((side, side * 16 // 9, 3), np.uint8)
    predict_frames([blank] * batch_size)   # predict nothing, but warm up the real batch shape
    try:
        load_pose_model()                  # also downloads the pose weights on first run
    except Exception as exc:
        # Don't stop /analyze from working just because the pose model is unavailable
        print(f"WARNING: pose model could not be loaded at startup "
              f"({type(exc).__name__}: {exc}). /pose_estimation will retry on first use.")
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

# /pose_estimation (POST) and /pose_estimation/{job_id}/video (GET).
# Without this line those URLs do not exist, which is the 404 you saw.
app.include_router(pose_router)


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