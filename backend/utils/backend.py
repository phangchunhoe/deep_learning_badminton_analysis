# utils/backend.py
"""Hardware detection, model loading and batched YOLO detection."""

import shutil
import threading
from functools import lru_cache

import numpy as np
import torch
from ultralytics import YOLO

from config import (
    MODEL_PATH,
    CONFIDENCE,
    DEVICE,
    IMG_SIZE,
    MAX_DET,
    OPENVINO_MODEL_PATH,
    NVIDIA_BATCH_SIZE,
    USE_TENSORRT,
    TENSORRT_ENGINE_PATH,
)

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


predict_kwargs = dict(
    conf=CONFIDENCE,
    imgsz=IMG_SIZE,
    max_det=MAX_DET,
    device=run_device,
    verbose=False,
)
if use_half:
    predict_kwargs["half"] = True   # FP16 on NVIDIA only


def predict_frames(frames):
    """Detect on a list of frames. Returns one result per frame, in the same order."""
    with inference_lock:
        if not batching:
            # Intel / CPU: one frame at a time, exactly as before
            return [model.predict(frame, **predict_kwargs)[0] for frame in frames]

        count = len(frames)
        batch = list(frames)
        if engine_batch and count < engine_batch:
            # A TensorRT engine only accepts its exact batch size, so pad with copies
            # of the last frame and throw the extra results away
            batch += [frames[-1]] * (engine_batch - count)

        results = model.predict(batch, **predict_kwargs)
        return list(results[:count])