# Improve performance for intel GPUs

"""Convert the PyTorch model to OpenVINO (run once, and again after retraining).

    python export_openvino.py                  # models/vision.pt, FP16
    python export_openvino.py models/other.pt

Then set  model.filename: vision_openvino_model  in config.yaml.
"""
import sys

from ultralytics import YOLO

from config import IMG_SIZE, MODEL_DIR

source = sys.argv[1] if len(sys.argv) > 1 else str(MODEL_DIR / "vision.pt")

# dynamic=True lets a 16:9 frame run at 416x256 like the .pt model does,
# instead of being padded to a 416x416 square (which is wasted work).
folder = YOLO(source).export(format="openvino", imgsz=IMG_SIZE, quantize=16, dynamic=True)
print(f"Exported to {folder}")