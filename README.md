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
- TensorRT (to better utilise NVIDIA GPUs)

---

## What the app does

1. **Analyse** (`POST /analysis`): the video is uploaded and goes through `vision.pt` once.
   The backend finds the court, tracks the players and returns ONE JSON file. No video is
   written, nothing is kept on disk.
2. **View**: the web page plays the original video from the local file and draws everything
   (court lines, boxes, players, mini court, heatmap) on top of it from the JSON.
3. **Export** (`POST /export`): the video and the JSON are uploaded again and the server draws
   the stored data onto the video. **No detection is run again**, so it is much faster.

### Backend files

| File | Job |
|---|---|
| `main.py` | Starts the app, warms up the model, registers the routes |
| `config.py` / `config.yaml` | All settings |
| `utils/backend.py` | Hardware detection, model loading, batched detection |
| `utils/inference.py` | The single inference pass over the video (reader + GPU + CPU threads) |
| `utils/analysis.py` | Detections, court calibration, camera motion and player tracking -> JSON |
| `utils/court.py` | The court model, calibration and image <-> court conversion |
| `utils/pose_config.py` | Settings for court calibration and player tracking |
| `utils/analysis_routes.py` | `POST /analysis` and `POST /export` |
| `utils/render.py` | Draws a stored analysis onto a video (export only) |
| `utils/pipeline.py` | reader -> draw -> writer pipeline (export only) |
| `utils/ffmpeg_utils.py` | ffmpeg / encoder setup and the H.264 writer |
| `utils/decoding.py` | Optional GPU video decoding |
| `utils/frames.py` | Resizing and cached overlay drawing |

---

## When importing a new `model.pt` file, remember to:
One is for Intel Arc GPU, the other is for NVIDIA's GPUs
``` bash
py .\backend\exports\export_openvino.py
py .\backend\exports\export_tensorrt.py
```
(Adjust the path if your export scripts live somewhere else.)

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
  analysis_fps: 10            # fresh detections per second of video (frames in between are skipped)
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

`config.yaml` also holds the video encoder, the video decoder, the NVIDIA batch size and the
TensorRT switch. Look at `config.py` for the exact names.

Court calibration and player tracking are tuned in `backend/utils/pose_config.py`
(line colour thresholds, how many frames are used for calibration, tracker thresholds,
smoothing, which part of the court counts as "a player").

# Theory (about the technologies used):

## How the court follows the camera

The court is **not** found once and then frozen. Each analysed frame gets its own court
position, in three steps:

1. **Calibrate.** `vision.pt` finds the court markings (`L_cross`, `T_cross`, `small_t_cross`
   boxes). Their centres give a rough fit, which is then snapped onto the painted white
   lines (sub-pixel). This is done on about 30 frames spread across the video and the
   results are merged with a median, so one bad frame cannot spoil it.
2. **Follow the camera.** Between analysed frames, the background (floor, walls, lines; the
   players are masked out) is tracked with optical flow. That gives how the camera moved
   since the first frame.
3. **One matrix per frame.** `court position in this frame = camera motion x calibration`.
   It is stored as `frames[i].H` in the JSON.

The web page and the exported video both read `frames[i].H` and blend between two analysed
frames, so the lines glide with the video. `calibration.h_court_to_img` in the JSON is only
the single reference calibration and must **not** be used for drawing.

Player positions use the midpoint of the bottom edge of each player box as the foot point,
projected through that frame's matrix to metres on the court.

Everything uses `vision.pt` only (boxes). There is no keypoint or pose model.

---

## How video analysis was made faster

### Before
The backend did one step at a time for each frame: read it, draw on it, save it.
When all frames were done, it converted the whole video a second time so the
browser could play it.

### What changed

1. **The video is saved once, not twice.** Frames go straight to FFmpeg, which
   writes the browser-ready video directly. The large temporary file is gone.
2. **Several jobs run at the same time** (see "How multithreading is used" below).
3. **Only some frames are analysed.** Detection runs a set number of times per
   second of video (`analysis_fps`). In the analysis pass the frames in between are
   skipped without being converted.
4. **Analysis is done once, export is just drawing.** The expensive part (detection,
   tracking, court calibration) runs only in `/analysis`. `/export` replays the stored JSON.
5. **The model is warmed up when the server starts.** The first upload no longer
   pays the setup time.
6. **OpenVINO support (Intel).** The model can be converted to a format that
   runs faster on Intel hardware.
7. **TensorRT and batching (NVIDIA).** Several frames are detected in ONE call,
   and the model can be converted to a TensorRT engine.
8. **Hardware is detected automatically.** NVIDIA first, then Intel GPU, then CPU.

---

## How multithreading is used

Python threads fit this job because the slow parts are not plain Python: OpenCV and NumPy
release the GIL while they work, GPU calls wait on the GPU, and FFmpeg runs as a separate
program. So the stages really do overlap. Stages are joined by small queues
(`queue.Queue`), which also limit memory use, because a stage that gets too far ahead
simply waits. A shared `stop` event is set when any stage fails, so no thread waits forever.

### `/analysis` (inference pass, `utils/inference.py`)

```
 reader thread           main thread                 post thread
 -------------           -----------                 -----------
 decode + downscale  ->  collect a batch,        ->  tracking (ByteTrack),
 (only analysed          detect on the GPU           camera motion (optical flow),
 frames are kept)        in ONE call                 court calibration
        |                      |                            |
        +--- read_queue -------+------- post_queue ---------+
```

- **Reader thread:** decodes the video and downscales it. Frames that are not analysed are
  skipped with `grab()`, which is cheaper than a full read.
- **Main thread:** collects `batch_size` frames and runs `vision.pt` on them. This is the
  GPU stage. A lock (`inference_lock`) stops two requests from using the model at once.
- **Post thread:** the CPU work. It runs while the GPU is already detecting the next batch,
  so the GPU does not wait for tracking and calibration.
- Frames stay **in order** the whole way, because the tracker and the camera motion depend
  on the order.
- `analysis_lock` allows one analysis at a time, because the tracker keeps state and the
  GPU is shared.

### `/export` (`utils/pipeline.py`)

```
 reader thread           main thread               writer thread
 -------------           -----------               -------------
 decode + downscale  ->  draw the stored data  ->  send frames to FFmpeg
                         on each frame             (encoding)
        |                      |                          |
        +--- read_queue -------+------ write_queue -------+
```

- **Reader thread:** decodes and downscales.
- **Main thread:** draws the court lines, boxes and players from the JSON directly onto
  each frame. The court matrix is blended between analysed frames, so the lines follow
  every frame, not only the analysed ones.
- **Writer thread:** pipes finished frames into FFmpeg.
- Unreadable frames are replaced with the previous frame (`REPEAT`) so the video keeps its
  length.
- The pipeline still supports the older mode where detection runs on every Nth frame and
  the drawing is cached and reused in between (`DetectionAnalyzer`).

### Separate processes (not Python threads)

- **GPU decoding** (`utils/decoding.py`): FFmpeg runs as its own process and sends small,
  already-resized frames through a pipe.
- **Encoding** (`utils/ffmpeg_utils.py`): another FFmpeg process receives the frames and
  writes the MP4. NVENC or Quick Sync does the encoding when available.

Because these are separate processes, decoding and encoding run in parallel with the
Python threads above.

### Where time still goes

- The slowest stage sets the speed. In `/analysis` that is one of: decoding, the GPU
  detection, or the CPU post stage. In `/export` it is decoding or encoding.
- **How to find out:** print `read_queue.qsize()` and `post_queue.qsize()` with the progress
  line. If the read queue is empty, decoding is the limit. If it is full and the post queue
  is empty, the GPU is the limit. If both are full, the CPU post stage is the limit.
- The read queue must hold at least a couple of batches, or the GPU waits for frames.

---

### How the GPU is used

| Step | NVIDIA | Intel Arc | If the GPU can't |
|---|---|---|---|
| 1. Decode | FFmpeg NVDEC | FFmpeg Quick Sync (QSV) | OpenCV on the CPU |
| 2. Resize | `scale_cuda` (on the GPU) | `vpp_qsv` (on the GPU) | OpenCV on the CPU |
| 3. Detect | PyTorch CUDA or a TensorRT engine, FP16, **batched** | OpenVINO model, FP16, one frame per call | PyTorch on the CPU |
| 4. Encode | `h264_nvenc` | `h264_qsv` | `libx264` on the CPU |

The CPU still tracks players, follows the camera, calibrates the court, draws the overlays,
moves frames between steps and runs the web server.

**Things to know**
- Detection uses an Intel GPU only with the OpenVINO model. If an Intel GPU is found but
  the OpenVINO model has not been exported, the server falls back to the CPU and prints why.
- With NVIDIA, a TensorRT engine only works for the batch size and image size it was
  exported with. If it fails to load, the server falls back to the PyTorch model.
- Videos with a rotation tag (common from phones) are decoded and resized on the CPU.
- With more than one Intel GPU, detection prefers the dedicated card. Decoding and
  encoding use whichever one FFmpeg picks by default.
- Intel detection is one frame per call, because batching is NVIDIA-only for now.
  Trying a batch on Intel could help or hurt, so measure before keeping it.
- **The Intel GPU features have not been tested on an Intel GPU yet.**

**Checking it works:** the console should show lines like these.
```
Detection: NVIDIA ... (CUDA)          or   Detection: Intel GPU.0 (... Arc ...)
Detection batch size: ...
Decoding: GPU (nvdec)                 or   Decoding: GPU (qsv)
Video encoder: h264_nvenc             or   Video encoder: h264_qsv
```
If you see `Decoding: CPU (OpenCV)` or `Video encoder: libx264`, that step is on the CPU.

### Technologies used
Python, FastAPI, Uvicorn, Ultralytics YOLO, PyTorch, OpenVINO, TensorRT, OpenCV, NumPy,
SciPy, FFmpeg (NVDEC / NVENC / Quick Sync), React, and Python threads and queues.

### Files changed
| File | Change |
|---|---|
| `main.py` | Slimmed down: startup warm-up and routes only |
| `utils/backend.py` | New: GPU detection, model loading, batching |
| `utils/ffmpeg_utils.py` | New: encoder selection, FFmpeg writer |
| `utils/decoding.py` | New: GPU decoding |
| `utils/frames.py` | New: resizing, cached overlays |
| `utils/pipeline.py` | New: reader -> draw -> writer pipeline (export) |
| `utils/inference.py` | New: reader -> GPU detection -> CPU post-processing (analysis) |
| `utils/analysis.py`, `utils/court.py`, `utils/pose_config.py` | New: court calibration, camera motion, player tracking |
| `utils/analysis_routes.py`, `utils/render.py` | New: `/analysis` and `/export` |
| `config.py` / `config.yaml` | New settings (encoder, decoder, device, batch size) |
| `exports/export_openvino.py`, `exports/export_tensorrt.py` | Convert the model for Intel / NVIDIA |
| `src/Analysis.jsx` | Draws the court from `frames[i].H` for the current video time |

### Test results
Test video: 60 seconds, 1080p. These were measured on the **old single-endpoint version**
(detect and draw in one pass), before the analysis / export split.

| Version | Time |
|---|---|
| Original code | 48 s |
| New code, normal model | 32 to 34 s |
| New code, OpenVINO model | 29 to 31 s |

These were measured on a 2-core CPU with a public `yolo26n` model, not our own
model. **The GPU features have not been tested on an Intel GPU yet.** Times on
other computers will be different. The current `/analysis` and `/export` have not been
timed yet.

### Turning on OpenVINO and the GPU (Intel)
1. Install FFmpeg with Quick Sync (QSV) support and update the Intel graphics driver.
2. In the backend folder, run `pip install -U ultralytics openvino`.
3. Run `python export_openvino.py`.
4. Start the server. With `device: auto` it picks the Intel GPU and the OpenVINO model
   automatically. The console shows whether each step uses the GPU or CPU.

## On NVIDIA GPUs
- Frames are detected in batches, so the GPU gets many frames per call and stays busy.
- TensorRT converts the model to a format made for NVIDIA GPUs, which runs much faster.
  Re-run `export_tensorrt.py` on each machine, because an engine only works on the GPU and
  TensorRT version it was built with.
- NVDEC decodes and `scale_cuda` resizes on the GPU, and NVENC encodes the export.