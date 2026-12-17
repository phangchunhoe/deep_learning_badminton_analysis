from ultralytics import YOLO
import torch

model = YOLO("./backend/models/vision.pt")

results = model.predict(
    "./backend/debug/test_1.jpg",
    device="xpu:0",
    verbose=True
)

torch.xpu.synchronize()

print("YOLO GPU inference successful!")