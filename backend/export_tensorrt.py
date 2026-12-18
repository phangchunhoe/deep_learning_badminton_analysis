# Speed up detection on NVIDIA GPUs

"""Convert the PyTorch model to a TensorRT engine (run once on the NVIDIA machine,
and again after retraining, changing batch_size/image_size, or updating the GPU
driver or TensorRT).

    python export_tensorrt.py                  # models/vision.pt
    python export_tensorrt.py models/other.pt

Needs an NVIDIA GPU, the CUDA build of PyTorch and the tensorrt package
(pip install tensorrt). The export takes a few minutes. An engine only works on the
GPU model and TensorRT version it was built with, so build it on the machine that
will run it.

The engine's batch size is fixed. It is named after batch_size and image_size from
config.yaml, so main.py only uses an engine that matches the current settings.
"""
import sys
from pathlib import Path

import torch
from ultralytics import YOLO

from config import IMG_SIZE, MODEL_PATH, NVIDIA_BATCH_SIZE, TENSORRT_ENGINE_PATH

if not torch.cuda.is_available():
    sys.exit("No CUDA GPU visible to PyTorch - install the CUDA build of torch and check the driver.")

source = sys.argv[1] if len(sys.argv) > 1 else str(MODEL_PATH)

exported = YOLO(source).export(
    format="engine",
    half=True,                  # FP16
    imgsz=IMG_SIZE,
    batch=NVIDIA_BATCH_SIZE,    # fixed batch size baked into the engine
    device=0,
)

# Rename the engine so its name records the batch size and image size it was built for
TENSORRT_ENGINE_PATH.unlink(missing_ok=True)
Path(exported).replace(TENSORRT_ENGINE_PATH)
print(f"Exported to {TENSORRT_ENGINE_PATH}")