
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from ultralytics import YOLO

import cv2
import shutil
import uuid
from pathlib import Path
import uvicorn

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
async def analyze_video(video: UploadFile = File(...)):

    # Generate unique filenames
    job_id = str(uuid.uuid4())

    input_path = UPLOAD_DIR / f"{job_id}_{Path(video.filename).name}"
    output_path = RESULT_DIR / f"{job_id}_annotated.mp4"

    # Save uploaded video
    with input_path.open("wb") as buffer:
        shutil.copyfileobj(video.file, buffer)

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

    # Create output video
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(
        str(output_path),
        fourcc,
        fps,
        (width, height)
    )

    try:
        while True:

            ret, frame = cap.read()

            if not ret:
                break

            # Run YOLO detection
            results = model.predict(
                frame,
                conf=0.25,
                verbose=False
            )

            # Draw bounding boxes
            annotated_frame = results[0].plot()

            writer.write(annotated_frame)

    finally:
        cap.release()
        writer.release()
        input_path.unlink(missing_ok=True)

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
