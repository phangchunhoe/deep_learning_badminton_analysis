import shutil
import subprocess
import threading
import time
import traceback
import uuid
from pathlib import Path

import cv2
import uvicorn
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
    VIDEO_CODEC,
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
)

# All tunable settings live in config.yaml (loaded by config.py).

app = FastAPI()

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

# Load the trained model once. The lock stops two requests from using the
# same predictor at the same time (YOLO predictors are not thread-safe).
model = YOLO(str(MODEL_PATH))
inference_lock = threading.Lock()


def downscale_frame(frame):
    """Shrink a frame so its shorter side equals DOWNSCALE_SHORT_SIDE (720 -> "720p").
    Works for landscape and portrait video, never enlarges, keeps sizes even."""
    if not DOWNSCALE_SHORT_SIDE:
        return frame

    h, w = frame.shape[:2]
    short_side = min(h, w)
    if short_side <= DOWNSCALE_SHORT_SIDE:
        return frame

    scale = DOWNSCALE_SHORT_SIDE / short_side
    new_w = max(2, int(round(w * scale / 2)) * 2)
    new_h = max(2, int(round(h * scale / 2)) * 2)
    return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)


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


def to_browser_mp4(src: Path, dst: Path) -> Path:
    """OpenCV's 'mp4v' output will not play in Chrome/Firefox.
    Re-encode to H.264 with ffmpeg so the <video> tag can play it."""
    ffmpeg = find_ffmpeg()
    if ffmpeg is None:
        print("WARNING: ffmpeg not found on PATH - returning mp4v file, "
              "which most browsers cannot play.")
        return src

    if MAX_OUTPUT_WIDTH:
        # Shrink big videos (never enlarge); keep both sides even, as H.264 requires
        video_filter = f"scale='trunc(min({MAX_OUTPUT_WIDTH},iw)/2)*2':-2"
    else:
        video_filter = "scale=trunc(iw/2)*2:trunc(ih/2)*2"

    print("Re-encoding for browser playback...")
    cmd = [
        ffmpeg, "-y", "-loglevel", "error",
        "-i", str(src),
        "-vf", video_filter,
        "-c:v", "libx264", "-preset", "veryfast",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(dst),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        print(f"WARNING: ffmpeg re-encode failed: {result.stderr.strip()}")
        return src

    if not KEEP_RESULTS:
        src.unlink(missing_ok=True)
    return dst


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
    raw_path = RESULT_DIR / f"{job_id}_raw.mp4"
    final_path = RESULT_DIR / f"{job_id}_annotated.mp4"

    # Save uploaded video
    with input_path.open("wb") as buffer:
        shutil.copyfileobj(video.file, buffer)
    print(f"Saved upload: {input_path.name} ({input_path.stat().st_size / 1e6:.1f} MB)")

    cap = cv2.VideoCapture(str(input_path))

    # Check the capture opened BEFORE trusting any of its properties
    if not cap.isOpened():
        cap.release()
        input_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Unable to read uploaded video")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps <= 0 or width <= 0 or height <= 0 or total_frames <= 0:
        cap.release()
        input_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Video metadata is invalid")

    frame_interval = max(1, round(fps / ANALYSIS_FPS))
    total_analysis_frames = (total_frames + frame_interval - 1) // frame_interval

    print(f"Frames: {total_frames} | FPS: {fps:.2f} | Size: {width}x{height}")
    print(f"Detecting every {frame_interval} frames ({total_analysis_frames} detections)")

    writer = None   # created from the first decoded frame so the sizes always match

    frame_count = 0
    processed_frames = 0
    bad_streak = 0
    total_bad = 0
    last_result = None      # most recent YOLO result, reused on skipped frames
    last_output = None      # most recent frame written, reused if a read fails
    progress_every = max(1, int(fps))
    truncated = False
    succeeded = False
    start_time = time.time()

    try:
        while True:
            ret, frame = cap.read()

            if not ret:
                # cap.read() returns False both at the true end of the video
                # AND when the decoder hits a bad packet. Tell them apart.
                if frame_count >= total_frames * EOF_TOLERANCE:
                    break  # genuine end of video

                bad_streak += 1
                total_bad += 1

                if last_output is None or bad_streak > MAX_BAD_READS:
                    print(f"ERROR: decoder gave up at frame {frame_count}/{total_frames}. "
                          f"The input video is probably damaged at this point.")
                    break

                # Repeat the previous frame so the output keeps its duration
                writer.write(last_output)
                frame_count += 1
                continue

            bad_streak = 0

            # Downscale BEFORE detection, drawing and writing: everything after
            # this point works on the smaller frame.
            frame = downscale_frame(frame)

            if writer is None:
                # Use the real (downscaled) frame size. OpenCV silently writes
                # nothing when the writer size and the frame size don't match.
                frame_h, frame_w = frame.shape[:2]
                print(f"Processing at {frame_w}x{frame_h} (source is {width}x{height})")
                writer = cv2.VideoWriter(
                    str(raw_path),
                    cv2.VideoWriter_fourcc(*VIDEO_CODEC),
                    fps,
                    (frame_w, frame_h),
                )
                if not writer.isOpened():
                    raise HTTPException(status_code=500,
                                        detail="Unable to create output video")

            if frame_count % frame_interval == 0:
                with inference_lock:
                    results = model.predict(
                        frame,
                        conf=CONFIDENCE,
                        imgsz=IMG_SIZE,
                        max_det=MAX_DET,
                        device=DEVICE,
                        verbose=False,
                    )
                last_result = results[0]
                annotated_frame = last_result.plot()
                processed_frames += 1

            elif last_result is not None:
                # Re-draw the latest detections on the current frame so the
                # boxes stay visible instead of flashing for 1 frame/second.
                annotated_frame = last_result.plot(img=frame)

            else:
                annotated_frame = frame

            writer.write(annotated_frame)
            last_output = annotated_frame
            frame_count += 1

            if frame_count % progress_every == 0 or frame_count == total_frames:
                elapsed = max(time.time() - start_time, 1e-6)
                speed = frame_count / elapsed
                remaining = max(total_frames - frame_count, 0) / speed
                print(
                    f"Progress: {frame_count / total_frames * 100:.1f}% | "
                    f"Detections: {processed_frames}/{total_analysis_frames} | "
                    f"Speed: {speed:.1f} video FPS | "
                    f"Elapsed: {elapsed:.0f}s | Remaining: {remaining:.0f}s"
                )

        truncated = frame_count < total_frames * EOF_TOLERANCE
        if truncated:
            print(f"WARNING: output is truncated - wrote {frame_count} of "
                  f"{total_frames} frames.")
        if total_bad:
            print(f"WARNING: {total_bad} unreadable frame(s) were replaced "
                  f"by the previous frame.")
        succeeded = True

    finally:
        cap.release()
        if writer is not None:
            writer.release()
        input_path.unlink(missing_ok=True)
        if not succeeded:
            raw_path.unlink(missing_ok=True)   # don't leave half-written files

    if not raw_path.exists() or raw_path.stat().st_size < 1024:
        raw_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500,
                            detail="No video frames were written to the output file")
    print(f"Raw output: {raw_path.stat().st_size / 1e6:.1f} MB")

    output_path = to_browser_mp4(raw_path, final_path)
    print(f"Output ready: {output_path} ({output_path.stat().st_size / 1e6:.1f} MB)")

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