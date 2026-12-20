# utils/analysis_routes.py
"""Analysis endpoints.

    POST /analysis   upload a video -> JSON (calibration, every detection, tracked players in
                     court metres, summary). The ONLY place where inference runs. No video is
                     written, nothing is kept on disk.
    POST /export     upload the same video + the JSON from /analysis -> annotated MP4.
                     Draws the stored data, so no detection is run again.

main.py needs:
    from utils.analysis_routes import router
    app.include_router(router)
"""

import json
import shutil
import time
import traceback
import uuid
from pathlib import Path

import cv2
import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, Response, UploadFile
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask
from utils import progress

from config import UPLOAD_DIR, RESULT_DIR, EOF_TOLERANCE, KEEP_RESULTS, PROFILE
from utils.analysis import Analyzer, analysis_lock
from utils.court import CalibrationError
from utils.decoding import open_frame_source
from utils.frames import target_size
from utils.inference import frame_interval_for, run_inference
from utils.pipeline import run_pipeline
from utils.render import ReplayAnalyzer

router = APIRouter()

# orjson is several times faster than FastAPI's jsonable_encoder + json.dumps and understands
# numpy values. pip install orjson. Without it we fall back to the standard library.
try:
    import orjson

    def _dumps(obj) -> bytes:
        return orjson.dumps(obj, option=orjson.OPT_SERIALIZE_NUMPY)
except ImportError:
    print("WARNING: orjson is not installed, JSON output will be slow. Run: pip install orjson")

    def _np_default(o):
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(f"Cannot serialise {type(o).__name__}")

    def _dumps(obj) -> bytes:
        return json.dumps(obj, default=_np_default).encode()


def _open(input_path):
    """Open the saved upload and read its properties (raises HTTPException if unusable)."""
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        cap.release()
        raise HTTPException(status_code=400, detail="Unable to read uploaded video")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0 or width <= 0 or height <= 0 or total_frames <= 0:
        cap.release()
        raise HTTPException(status_code=400, detail="Video metadata is invalid")
    return cap, fps, width, height, total_frames


# --- POST /analysis ---------------------------------------------------------------------------

@router.post("/analysis")
def analysis(video: UploadFile = File(...), job_id: str = Form("")):
    # An unhandled exception would reach the browser as a vague "Failed to fetch" because
    # error responses lack the CORS headers, so turn everything into an HTTPException.
    try:
        return _analyse(video, job_id)
    except HTTPException:
        raise
    except CalibrationError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}")

@router.get("/analysis/progress/{job_id}")
def analysis_progress(job_id: str):
    return progress.snapshot(job_id) or {"phase": "unknown", "done": 0, "total": 0}

def _analyse(video: UploadFile, job_id: str = ""):
    progress.start(job_id)
    input_path = UPLOAD_DIR / f"{uuid.uuid4()}_{Path(video.filename).name}"
    start_time = time.time()
    cap = None
    source = None
    analyzer = None

    try:
        with input_path.open("wb") as buffer:
            shutil.copyfileobj(video.file, buffer)
        print(f"Saved upload: {input_path.name} ({input_path.stat().st_size / 1e6:.1f} MB)")

        cap, fps, width, height, total_frames = _open(input_path)
        print(f"Frames: {total_frames} | FPS: {fps:.2f} | Size: {width}x{height}")

        analyzer = Analyzer(total_frames)
        frame_interval = frame_interval_for(fps)
        pass_start = time.time()
        with analysis_lock:
            progress.update(job_id, phase="inferring", done=0,
                            total=-(-total_frames // frame_interval))
            source = open_frame_source(input_path, cap, width, height, frame_interval)
            frames_read = run_inference(
                source, fps, total_frames, analyzer,
                on_progress=lambda d, t: progress.update(job_id, done=d, total=t))
        pass_seconds = time.time() - pass_start

        if frames_read == 0:
            raise HTTPException(status_code=500, detail="No frames could be read from the video")
        truncated = frames_read < total_frames * EOF_TOLERANCE

        progress.update(job_id, phase="finishing")
        finish_start = time.time()
        result = analyzer.finish(truncated)
        finish_seconds = time.time() - finish_start

    finally:
        if analyzer is not None:
            analyzer.close()
        if source is not None and source is not cap:
            source.release()
        if cap is not None:
            cap.release()
        input_path.unlink(missing_ok=True)

    cal = result["calibration"]
    print(f"Court calibration: quality {cal['quality']:.2f}, "
          f"{cal['frames_used']}/{cal['frames_tried']} frames, "
          f"spread {cal['spread_px']:.1f}px, static={cal['camera_static']}")

    # Serialise ourselves: skips FastAPI's slow jsonable_encoder. The CORS middleware still
    # adds its headers to this Response.
    dump_start = time.time()
    body = _dumps(result)
    dump_seconds = time.time() - dump_start
    print(f"Serialised JSON: {len(body) / 1e6:.1f} MB in {dump_seconds:.2f}s")

    if PROFILE:
        print(analyzer.report())
        print(f"=== Request timeline: inference pass {pass_seconds:.1f}s | finish() {finish_seconds:.1f}s "
              f"| JSON {dump_seconds:.1f}s | total {time.time() - start_time:.1f}s ===")
    print(f"Analysis finished in {time.time() - start_time:.1f}s")

    # # Debug copy of the output
    # out = RESULT_DIR / f"{input_path.stem}_analysis.json"
    # out.write_bytes(body)
    # print(f"JSON file written: {out}")

    return Response(content=body, media_type="application/json")


# --- POST /export -----------------------------------------------------------------------------

@router.post("/export")
def export(video: UploadFile = File(...),
           data: UploadFile = File(...),      # a FILE part: plain form fields are capped at 1 MB
           detections: bool = Form(True),
           players: bool = Form(True),
           court: bool = Form(True),
           minimap: bool = Form(True)):
    try:
        return _export(video, data, {"detections": detections, "players": players,
                                     "court": court, "minimap": minimap})
    except HTTPException:
        raise
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}")


def _export(video: UploadFile, data: UploadFile, layers: dict):
    try:
        payload = json.load(data.file)
        replay = ReplayAnalyzer(payload, layers)
        expected_size = list(payload["frame_size"])
    except (ValueError, KeyError, TypeError) as exc:
        raise HTTPException(status_code=400,
                            detail=f"The analysis data is not valid ({type(exc).__name__}: {exc})")

    job_id = str(uuid.uuid4())
    input_path = UPLOAD_DIR / f"{job_id}_{Path(video.filename).name}"
    output_path = RESULT_DIR / f"{job_id}_export.mp4"
    start_time = time.time()
    cap = None
    source = None
    succeeded = False

    try:
        with input_path.open("wb") as buffer:
            shutil.copyfileobj(video.file, buffer)

        cap, fps, width, height, total_frames = _open(input_path)

        # The boxes are in pixels of the downscaled frames: the video must give the same size
        w, h = target_size(width, height)
        if abs(w - expected_size[0]) > 1 or abs(h - expected_size[1]) > 1:
            raise HTTPException(status_code=400,
                                detail="This video does not match the analysis data "
                                       "(different frame size). Export the video that was analysed.")

        # The export writes every frame, so no frame skipping here (frame_interval stays 1)
        source = open_frame_source(input_path, cap, width, height)
        written = run_pipeline(source, output_path, fps, total_frames, analyzer=replay)

        if written == 0 or not output_path.exists() or output_path.stat().st_size < 1024:
            raise HTTPException(status_code=500,
                                detail="No video frames were written to the output file")
        succeeded = True

    finally:
        if source is not None and source is not cap:
            source.release()
        if cap is not None:
            cap.release()
        input_path.unlink(missing_ok=True)
        if not succeeded:
            output_path.unlink(missing_ok=True)

    print(f"Export finished in {time.time() - start_time:.1f}s "
          f"({output_path.stat().st_size / 1e6:.1f} MB)")
    return FileResponse(
        path=str(output_path),
        media_type="video/mp4",
        filename="annotated_video.mp4",
        background=None if KEEP_RESULTS else BackgroundTask(output_path.unlink, missing_ok=True),
    )