
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
import torch
from ultralytics import YOLO

import cv2
import shutil
import uuid
from pathlib import Path
import uvicorn
import time

app = FastAPI()

# Allow communication with React
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Import directories
from config import (
    MODEL_PATH,
    UPLOAD_DIR,
    RESULT_DIR,
    CONFIDENCE,
    VIDEO_CODEC,
    HOST,
    PORT
)

# Load your trained YOLO model once
model = YOLO(str(MODEL_PATH))


@app.get("/")
def home():
    return {"message": "Badminton Analysis API is running!"}


@app.post("/analyze")
def analyze_video(video: UploadFile = File(...)):

    # Generate unique filenames
    job_id = str(uuid.uuid4())

    input_path = UPLOAD_DIR / f"{job_id}_{Path(video.filename).name}"
    output_path = RESULT_DIR / f"{job_id}_annotated.mp4"

    print("Generated unique filenames")

    # Save uploaded video
    with input_path.open("wb") as buffer:
        shutil.copyfileobj(video.file, buffer)

    print("Saved Uploaded Video")

    # Open uploaded video
    cap = cv2.VideoCapture(str(input_path))

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if not cap.isOpened() or fps <= 0 or width <= 0 or height <= 0:
        cap.release()
        input_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=400,
            detail="Unable to read uploaded video"
        )

    # Get total frame count
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        cap.release()
        input_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=400,
            detail="Unable to determine video frame count"
        )

    print(f"Total Frames: {total_frames}")
    print(f"Original Video FPS: {fps}")

    # Analyse 2 frames per second
    analysis_fps = 1
    frame_interval = max(1, round(fps / analysis_fps))

    total_analysis_frames = (total_frames + frame_interval - 1) // frame_interval

    print(f"Analysis FPS: {analysis_fps}")
    print(f"Frames to Analyse: {total_analysis_frames}")

    # Create output video
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        str(output_path),
        fourcc,
        fps,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        input_path.unlink(missing_ok=True)

        raise HTTPException(
            status_code=500,
            detail="Unable to create output video"
        )

    # Initialise tracking variables
    frame_count = 0
    processed_frames = 0
    start_time = time.time()

    try:
        while True:

            ret, frame = cap.read()

            if not ret:
                break

            # Analyse only selected frames
            if frame_count % frame_interval == 0:

                # Resizing Frames
                # resized_frame = cv2.resize(frame, (640, 640))

                # Run YOLO detection
                results = model.predict(
                    frame,
                    conf=CONFIDENCE,
                    verbose=False,
                    max_det = 100,
                    imgsz = 416,
                    device="cpu",
                )

                # torch.xpu.synchronize()

                # Draw bounding boxes
                annotated_frame = results[0].plot()

                del results
                # torch.xpu.empty_cache()


                processed_frames += 1

            else:
                # Keep skipped frames unchanged
                annotated_frame = frame

            # Write every frame to preserve original video duration
            writer.write(annotated_frame)

            frame_count += 1

            # Display progress once per second of original video
            if frame_count % max(1, int(fps)) == 0 or frame_count == total_frames:

                elapsed_time = time.time() - start_time

                processing_fps = frame_count / elapsed_time

                progress = (frame_count / total_frames) * 100

                remaining_frames = total_frames - frame_count

                remaining_time = remaining_frames / processing_fps

                print(
                    f"Progress: {progress:.1f}% | "
                    f"Frames Analysed: {processed_frames}/{total_analysis_frames} | "
                    f"Speed: {processing_fps:.2f} Video FPS | "
                    f"Elapsed: {elapsed_time:.1f}s | "
                    f"Remaining: {remaining_time:.1f}s"
                )

    finally:
        cap.release()
        writer.release()
        input_path.unlink(missing_ok=True)

        print("Everything has been released")

    # Return processed video
    return FileResponse(
        path=str(output_path),
        media_type="video/mp4",
        filename="annotated_video.mp4"
    )


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=HOST,
        port=PORT,
        reload=True
    )
