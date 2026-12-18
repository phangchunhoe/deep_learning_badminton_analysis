# Deep Learning Model for Badminton 
(this is written by hand lol)

## How to Run:
Open 2 Terminals. 

### Frontend: 
On the first terminal, run: 
``` bash
npm run dev
```

### Backend: 
On second terminal, run: 
``` bash
npm run backend
```
These commands have been configured in the `package.json` in the root directory. 

## Note:
### Frontend:
The frontend is created by vite (`npm create vite`, with project configuration set as React solely)

### Backend:

The backend contains the YOLOv26 vision file (`backend/models/vision.pt`). 

It is configured the following technologies:

- Uvicorn (Web Server, listens to network port)
- FastAPI (Web Framework, to define API routes)
- OpenVino (to better utilise Intel GPUs)

---

## When importing a new `model.pt` file, remember to:
One is for Intel Arc GPU, the other is for NVIDIA's GPUs
``` bash
py .\backend\export_openvino.py
py .\backend\export_tensorrt.py
```

## Debugging:

### Check vision model:
```
py .\backend\debug\debug.py
```

## Parameters Configuration:
One can finetune the configuration in the `backend/config.yaml` file to finetune the params shown here:

``` yaml
...
model:
  filename: vision.pt
  confidence: 0.25
...
processing:
  device: auto                # auto, cpu, xpu or xpu:1 (the GPU needs an OpenVINO-exported model)
  image_size: 416             # YOLO input size; smaller = faster, larger = more accurate
  max_detections: 100         # maximum detections per analysed frame
  analysis_fps: 10             # fresh detections per second of video (frames in between reuse the last result)
  downscale_short_side: 720   # shrink every frame so its shorter side is this many pixels (720 = "720p"); null = off
  max_bad_reads: 30           # consecutive unreadable frames tolerated before giving up
  eof_tolerance: 0.98         # frame count is only an estimate; reaching this fraction counts as the end

# Debugging
debug:
  keep_results: true          # keep finished videos in the results folder (set false to delete after sending)

# API Configuration
api:
  host: 127.0.0.1
  port: 8001
```

# Theory (about the technologies used):


## How video analysis was made faster

### Before
The backend did one step at a time for each frame: read it, draw on it, save it.
When all frames were done, it converted the whole video a second time so the
browser could play it.

### What changed

1. **The video is saved once, not twice.** Frames go straight to FFmpeg, which
   writes the browser-ready video directly. The large temporary file is gone.
2. **Three jobs run at the same time.** While one frame is being saved, the next
   is being checked and another is being read.
3. **Boxes are drawn once and reused.** Detection runs a set number of times per
   second of video (`analysis_fps`, originally 2). The same drawing is placed on the frames in between.
4. **The model is warmed up when the server starts.** The first upload no longer
   pays the setup time.
5. **OpenVINO support (optional).** The model can be converted to a format that
   runs faster on Intel hardware.
6. **Intel Arc GPU support.** See the next section.

### How the GPU is used
The code is written to give the Intel Arc GPU the four heaviest video and model
jobs. **This has not been tested on an Intel GPU yet.**

| Step | What the GPU does | How | If the GPU can't |
|---|---|---|---|
| 1. Decode | Unpacks the uploaded video into frames | FFmpeg with Intel Quick Sync (QSV) | OpenCV on the CPU |
| 2. Resize | Shrinks each frame to 720p | FFmpeg `vpp_qsv` filter | OpenCV on the CPU |
| 3. Detect | Runs the YOLO model | OpenVINO, with the model in 16-bit (FP16) | OpenVINO or PyTorch on the CPU |
| 4. Encode | Packs the finished frames into an MP4 | FFmpeg `h264_qsv` | `libx264` on the CPU |

The CPU still draws the boxes, moves frames between steps and runs the web server.

**Things to know**
- Detection uses the GPU only with the OpenVINO model (see "Turning on OpenVINO
  and the GPU"). With `vision.pt` and `device: auto`, it runs on the CPU.
- Videos with a rotation tag (common from phones) are decoded and resized on the CPU.
- With more than one GPU, detection prefers the dedicated card. Decoding and
  encoding use whichever one FFmpeg picks by default.

**Checking it works:** the console should show these lines.
```
Video encoder: h264_qsv
Detection: GPU (... Arc ...)
Decoding: Intel GPU (QSV)
```

### Technologies used
Python, FastAPI, Uvicorn, Ultralytics YOLO, PyTorch, OpenVINO, OpenCV, NumPy,
FFmpeg (with Intel Quick Sync), and Python threads and queues.

### Files changed
| File | Change |
|---|---|
| `main.py` | All the speed-ups above |
| `config.py` | Reads the new settings |
| `config.yaml` | `codec` replaced by `encoder`, `decoder` added, `device` now `auto` |
| `export_openvino.py` | New: converts the model for OpenVINO |

### Test results
Test video: 60 seconds, 1080p.

| Version | Time |
|---|---|
| Original code | 48 s |
| New code, normal model | 32 to 34 s |
| New code, OpenVINO model | 29 to 31 s |

These were measured on a 2-core CPU with a public `yolo26n` model, not our own
model. **The GPU features have not been tested on an Intel GPU yet.** Times on
other computers will be different.

### Turning on OpenVINO and the GPU
1. Install FFmpeg with Quick Sync (QSV) support and update the Intel graphics driver.
2. In the backend folder, run `pip install -U ultralytics openvino`.
3. Run `python export_openvino.py`.
4. In `config.yaml`, set `model.filename` to `vision_openvino_model`.
5. Start the server. The console shows whether each step uses the GPU or CPU.

## On NVIDIAs GPUS
Used batched labelling, to run inference on multiple frames instantaneously. 
Utilises tensorrt, to convert it to a format more tailored for NVIDIA GPUs, to operate much faster 
