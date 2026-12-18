# pose_routes.py
"""Court position estimation endpoints (the /pose_estimation page).

    POST /pose_estimation                  upload a video -> JSON with calibration, per-frame
                                           player positions (metres), a summary and a video URL
    GET  /pose_estimation/{job_id}/video   the annotated video (deleted after download unless
                                           KEEP_RESULTS is set)

main.py only needs:
    from pose_routes import router as pose_router
    app.include_router(pose_router)
"""

import shutil
import time
import traceback
import uuid
from pathlib import Path

import cv2
from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

from config import UPLOAD_DIR, RESULT_DIR, EOF_TOLERANCE, KEEP_RESULTS
from utils.court import COURT_WIDTH, HALF_LENGTH, CalibrationError, calibrate
from utils.decoding import open_frame_source
from utils.pipeline import run_pipeline
from utils.pose_analyzer import PoseAnalyzer, pose_lock, summarize

router = APIRouter()

RESULT_MAX_AGE = 3600      # seconds an undownloaded result is kept on disk


def _purge_old_results():
    for path in RESULT_DIR.glob("*_pose.mp4"):
        if time.time() - path.stat().st_mtime > RESULT_MAX_AGE:
            path.unlink(missing_ok=True)


@router.post("/pose_estimation")
def pose_estimation(video: UploadFile = File(...)):
    # Same reason as /analyze: an unhandled exception would reach the browser as a vague
    # "Failed to fetch" because error responses lack the CORS headers.
    try:
        return _estimate(video)
    except HTTPException:
        raise
    except CalibrationError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}")


def _estimate(video: UploadFile):
    _purge_old_results()

    job_id = str(uuid.uuid4())
    input_path = UPLOAD_DIR / f"{job_id}_{Path(video.filename).name}"
    output_path = RESULT_DIR / f"{job_id}_pose.mp4"

    start_time = time.time()
    cap = None
    source = None
    succeeded = False

    try:
        with input_path.open("wb") as buffer:
            shutil.copyfileobj(video.file, buffer)
        print(f"Saved upload: {input_path.name} ({input_path.stat().st_size / 1e6:.1f} MB)")

        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
            raise HTTPException(status_code=400, detail="Unable to read uploaded video")

        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps <= 0 or width <= 0 or height <= 0 or total_frames <= 0:
            raise HTTPException(status_code=400, detail="Video metadata is invalid")

        # One pose job at a time: the tracker keeps state between frames
        with pose_lock:
            calibration = calibrate(input_path, total_frames)
            print(f"Court calibration: quality {calibration.quality:.2f}, "
                  f"{calibration.frames_used}/{calibration.frames_tried} frames, "
                  f"spread {calibration.spread_px:.1f}px, static={calibration.camera_static}")

            analyzer = PoseAnalyzer(calibration)
            source = open_frame_source(input_path, cap, width, height)
            written = run_pipeline(source, output_path, fps, total_frames, analyzer=analyzer)

        if written == 0 or not output_path.exists() or output_path.stat().st_size < 1024:
            raise HTTPException(status_code=500,
                                detail="No video frames were written to the output file")

        truncated = written < total_frames * EOF_TOLERANCE
        succeeded = True

    finally:
        if source is not None and source is not cap:
            source.release()
        if cap is not None:
            cap.release()
        input_path.unlink(missing_ok=True)
        if not succeeded:
            output_path.unlink(missing_ok=True)

    warnings = []
    if not calibration.camera_static:
        warnings.append("The camera seems to move during the video. Court positions assume a "
                        "fixed camera, so they may be inaccurate.")
    if calibration.quality < 0.7:
        warnings.append("The court lines matched only partly, so positions may be less accurate.")
    if truncated:
        warnings.append("Part of the video could not be read, so the result is shorter than the original.")

    print(f"Pose estimation finished in {time.time() - start_time:.1f}s")
    return {
        "job_id": job_id,
        "video_url": f"/pose_estimation/{job_id}/video",
        "fps": fps,
        "analysis_interval_frames": analyzer.frame_interval,
        "truncated": truncated,
        "court": {"width": COURT_WIDTH, "half_length": HALF_LENGTH},
        "calibration": calibration.info(),
        "warnings": warnings,
        "summary": {"players": summarize(analyzer.records)},
        "frames": analyzer.records,
    }


@router.get("/pose_estimation/{job_id}/video")
def pose_video(job_id: str):
    try:
        uuid.UUID(job_id)                       # only ever serve files we named ourselves
    except ValueError:
        raise HTTPException(status_code=404, detail="Result not found")

    path = RESULT_DIR / f"{job_id}_pose.mp4"
    if not path.exists():
        raise HTTPException(status_code=404,
                            detail="Result not found. It was already downloaded or has expired.")

    return FileResponse(
        path=str(path),
        media_type="video/mp4",
        filename="pose_estimation.mp4",
        background=None if KEEP_RESULTS else BackgroundTask(path.unlink, missing_ok=True),
    )