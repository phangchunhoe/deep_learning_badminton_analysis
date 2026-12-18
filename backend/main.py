# main.py
"""Badminton Analysis API.

All tunable settings live in config.yaml (loaded by config.py). The work is in:
    utils/backend.py          hardware detection, model loading, batched detection
    utils/inference.py        the single inference pass over the video (no video is written)
    utils/analysis.py         detections + court calibration + player tracking -> JSON
    utils/analysis_routes.py  POST /analysis (JSON) and POST /export (video from the JSON)
    utils/render.py           draws a stored analysis onto a video (export only)
    utils/pipeline.py         reader -> overlay -> writer pipeline (export only)
    utils/ffmpeg_utils.py     ffmpeg / encoder setup and the H.264 writer
    utils/decoding.py         optional GPU video decoding
    utils/frames.py           resizing and cached overlay drawing
"""

import time
from contextlib import asynccontextmanager

import numpy as np
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from config import DOWNSCALE_SHORT_SIDE, HOST, PORT
from utils.analysis_routes import router as analysis_router
from utils.backend import batch_size, predict_frames, select_backend
from utils.ffmpeg_utils import ffmpeg_setup


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Warm up at startup so the first request doesn't pay the initialisation cost
    start = time.time()
    ffmpeg_setup()                         # used by /export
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
)

app.include_router(analysis_router)


@app.get("/")
def home():
    return {"message": "Badminton Analysis API is running!"}


if __name__ == "__main__":
    uvicorn.run("main:app", host=HOST, port=PORT, reload=True)