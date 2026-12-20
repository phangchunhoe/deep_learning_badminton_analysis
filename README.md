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

---

# Backend

This section explains the backend in simple terms: what every file does, how the court is found
and drawn, and how the video is processed quickly.

## Contents
1. [The big picture](#1-the-big-picture)
2. [What each backend file does](#2-what-each-backend-file-does)
3. [How the court is found](#3-how-the-court-is-found)
   - 3.1 [The court as a map in metres](#31-the-court-as-a-map-in-metres)
   - 3.2 [What the deep learning model finds](#32-what-the-deep-learning-model-finds)
   - 3.3 [Which marking is which (labelling)](#33-which-marking-is-which-labelling)
   - 3.4 [From markings to a court position (homography)](#34-from-markings-to-a-court-position-homography)
   - 3.5 [Snapping the court onto the painted lines](#35-snapping-the-court-onto-the-painted-lines)
   - 3.6 [How the court lines are drawn](#36-how-the-court-lines-are-drawn)
   - 3.7 [Combining many frames](#37-combining-many-frames)
4. [When the camera moves](#4-when-the-camera-moves)
5. [Finding and tracking the players](#5-finding-and-tracking-the-players)
6. [How inference is fast](#6-how-inference-is-fast)
   - 6.1 [Do less work](#61-do-less-work)
   - 6.2 [Multithreading: the three-thread pipeline](#62-multithreading-the-three-thread-pipeline)
   - 6.3 [Using the GPU and the CPU well](#63-using-the-gpu-and-the-cpu-well)
   - 6.4 [Background jobs inside the CPU stage](#64-background-jobs-inside-the-cpu-stage)
   - 6.5 [Export is fast too](#65-export-is-fast-too)
   - 6.6 [Finding the slowest stage](#66-finding-the-slowest-stage)
7. [Key technologies at a glance](#7-key-technologies-at-a-glance)

---

## 1. The big picture

The backend answers one question: **"where is the court, and where are the players on it?"**

```
 video  ->  deep learning model (vision.pt)  ->  court markings + player boxes
                                                        |
        +-----------------------------------------------+
        v
   work out the court position in the image (geometry)
        v
   follow the camera if it moves
        v
   turn player boxes into positions in METRES on the court, give each player an ID
        v
   ONE JSON file  ->  the web page draws everything from it
```

Two ideas run through everything:

- **The deep learning model only does "seeing".** It draws boxes around things (court
  markings and people). It does not know where the court is in metres.
- **Normal maths (geometry) does the rest.** Boxes are turned into a court position,
  then into player positions in metres.

---

## 2. What each backend file does

### Entry point and settings

| File | What it does (simple version) |
|---|---|
| `main.py` | Starts the web app. On startup it "warms up" the model with a blank image, so the first real upload is not slow. Allows the React page to talk to the server (CORS). Registers the routes. |
| `config.py` | Reads `config.yaml` and turns each setting into a Python variable. Also checks for typos and stops the server at startup with a clear message. |
| `config.yaml` | All the knobs: model name, confidence, analysis fps, image size, GPU batch size, encoder, decoder, threads, port. |
| `utils/pose_config.py` | The knobs for court finding and player tracking: line colour thresholds, how many frames to calibrate on, tracker limits, smoothing. |

### The routes (what the web page talks to)

| File | What it does |
|---|---|
| `utils/analysis_routes.py` | Defines `POST /analysis` (video in, JSON out), `POST /export` (video + JSON in, annotated MP4 out) and `GET /analysis/progress/{job_id}` (the progress bar). It saves the upload to a temporary file, runs the work and always deletes the temporary file afterwards. Any error is turned into a proper HTTP error so the browser shows a real message instead of "Failed to fetch". It also uses `orjson` (a fast JSON writer) because the result is big. |
| `utils/progress.py` | A small in-memory notebook of how far each job is (`queued` -> `inferring` -> `finishing`, plus frames done / total). The page asks for it every moment to move the progress bar. Old jobs are forgotten after 10 minutes. |

### The analysis (the "brain")

| File | What it does |
|---|---|
| `utils/backend.py` | Finds out what hardware you have (NVIDIA, Intel GPU or CPU), loads the right version of the model, and runs detection on a **batch** of frames in one go. |
| `utils/inference.py` | Runs the single pass over the video using three threads (reader, GPU, CPU) so nothing waits around. |
| `utils/analysis.py` | The `Analyzer`. For every analysed frame it keeps the detections, follows the camera, and hands court calibration to background threads. At the end (`finish()`) it combines everything: court of every frame, player positions in metres, player IDs, summary stats -> one JSON. |
| `utils/court.py` | The court "map" (real BWF sizes), how to decide which marking is which, how to snap the court onto the painted lines, and how to combine many frames. |
| `utils/court_tracker.py` | Gives each player a stable ID, working in metres on the court (not pixels). |

### Video in and out

| File | What it does |
|---|---|
| `utils/decoding.py` | Reads video. If possible, the **GPU** decodes and shrinks each frame before it reaches Python. Otherwise falls back to OpenCV on the CPU. |
| `utils/frames.py` | Shrinks frames (shorter side = 720 px) and has the "overlay" trick for quickly drawing on video (see 6.5). |
| `utils/ffmpeg_utils.py` | Finds ffmpeg, picks the best video encoder (NVIDIA NVENC -> Intel Quick Sync -> CPU `libx264`), tests that it really works, and pipes frames into ffmpeg to get a browser-ready MP4. |
| `utils/pipeline.py` | The reader -> draw -> writer pipeline used by `/export`. |
| `utils/render.py` | `ReplayAnalyzer`: draws the stored JSON (court lines, boxes, players, mini court) onto the video. Runs **no** detection. |

---

## 3. How the court is found

### 3.1 The court as a map in metres

`utils/court.py` has a "map" of one half of a badminton court, using the real BWF sizes.
We call this the **world** (court) coordinates:

```
 x  = across the court   0 (left doubles sideline) ... 6.10 (right doubles sideline)
 y  = away from the net  0 (the net) ............... 6.70 (back boundary)

 net  y=0     |==========================|
              |                          |
 short service line  y=1.98  -------------------------
              |            |             |
              |            |  centre line|
 long service line   y=5.94  -------------------------
 back boundary       y=6.70  -------------------------
```

All the painted lines are stored as 8 line segments in `SEGMENTS` (short service line, long
service line, back boundary, left/right doubles sidelines, left/right singles sidelines, and
the centre line). This list is the **only** thing that says what a court looks like. The
exact same list is used to find the court and to draw it.

### 3.2 What the deep learning model finds

`vision.pt` (YOLO) looks at a frame and draws boxes with a class name:

| Class | What it is | Used for |
|---|---|---|
| `L_cross` | A corner where two lines meet as an "L" (the back corners) | Calibration |
| `T_cross` | Where a line ends on another as a "T" | Calibration |
| `small_t_cross` | The T where the centre line meets the short service line | Calibration |
| `person` | A person | Player tracking |

**Important:** a box is only a **rough hint**. A box can cover several line crossings at
once, so we treat the **centre of the box** as the *average position of the crossings inside
it*. That gives six "anchor" points on the court (metres):

| Anchor | Meaning | Court position (x, y) |
|---|---|---|
| `SL` | short-service row, left | (0.23, 1.98) |
| `SM` | short-service row, middle (the small T) | (3.05, 1.98) |
| `SR` | short-service row, right | (5.87, 1.98) |
| `BL` | back row, left corner | (0.23, 6.32) |
| `BM` | back row, middle | (3.05, 6.32) |
| `BR` | back row, right corner | (5.87, 6.32) |

(The back row sits at y = 6.32, halfway between the long service line 5.94 and the back
boundary 6.70, because one box covers both lines.)

So the model's job is: *"find these marking boxes"*. The next job is: *"which box is which
anchor?"*

### 3.3 Which marking is which (labelling)

The model only says "this is an L" or "this is a T". It does **not** say "this is the
back-left corner". The code works that out in two steps: **rules first, search as a backup.**

#### Step A: Rules (`assign_anchors`) - fast

The rules use simple layout logic:

1. The `small_t_cross` is always `SM`.
2. The two most confident `L_cross` boxes are the two back corners (`BL` and `BR`).
3. The `T_cross` closest to the **midpoint of the two L's** is the middle of the back row (`BM`).
4. Draw an imaginary line from `SM` towards the back of the court. Whether a point is on the
   **left or right** of that line tells us its side. This is done with a **cross product**:

   ```
   axis = (BM or midpoint of the L's) - SM         # arrow pointing to the back of the court
   r    = point - SM                               # arrow from SM to the point
   side = "R" if  axis.x * r.y - axis.y * r.x < 0  else "L"
   ```

   Because the side is measured relative to the court's own direction (not the screen's left
   and right), this works for **any camera direction**.
5. The remaining `T_cross` boxes sit on the short service line: they become `SL` / `SR`.

#### Step B: Search (`best_assignment`) - slower, but robust

If the rules fail (for example a false detection confuses them), the code **tries every
sensible labelling** and keeps the best one:

- Each class can only be certain anchors (`COMPAT`): an `L` can only be `BL` or `BR`;
  a `T` can be `SL`, `SR` or `BM`; the small T can only be `SM`.
- Each anchor is used at most once; each detection may also be left unused (false positive).
- At least 2 anchors must be on each row, so the maths never degenerates.
- Only the 8 most confident detections are tried (`CALIB_MAX_DETS`), to keep it quick.

#### How a labelling is judged (the "score")

Both the rules and the search are judged by the **same** test: *"if I put the court on the
image using this labelling, do the court lines land on the white painted lines?"*

```
score = (fraction of model-line points that land within 4 px of a white line pixel)
        + 0.01 x (number of markings used)
```

- Rules are accepted straight away if their score is at least `RULE_ACCEPT_SCORE` (0.55).
- Otherwise the search runs and the better score wins.
- A labelling below `ASSIGN_MIN_SCORE` (0.20) is thrown away.

#### Catching a mirrored court

A half court is left/right symmetric, so a labelling with every left and right swapped fits the
painted lines just as well. The code tells them apart by **handedness**: for a real camera
looking down at the court, the four corners (0,0) -> (W,0) -> (W,L) -> (0,L) must go round in
one fixed direction. The direction is found from the sign of the polygon area (the shoelace
formula):

```
area = 1/2 x sum( x_i * y_(i+1) - x_(i+1) * y_i )      # must be positive
```

`plausible()` also rejects a court that is folded (not convex) or absurdly small or large
(area under 2% or over 600% of the image).

### 3.4 From markings to a court position (homography)

Once each box is labelled, we know matching pairs: *"this spot on the court (metres) is at
this spot in the image (pixels)"*. A **homography** is a 3x3 matrix `H` that converts a flat
surface (the court floor) between the two:

```
 [ x' ]       [ X ]                         image x = x' / w'
 [ y' ]  = H  [ Y ]    (court point)        image y = y' / w'
 [ w' ]       [ 1 ]
```

- `H` has 8 unknown numbers, and every matching pair gives 2 equations, so **4 pairs are the
  minimum** (we have up to 6).
- OpenCV's `cv2.findHomography` solves it. It uses **RANSAC**: guess from a few pairs, see how
  many other pairs agree, repeat, and keep the guess most pairs agree with. This ignores a
  wrong box.
- The same matrix works backwards: `inverse(H)` turns an image point into court metres. This
  is how a player's feet in the picture become a position on the court.

This first `H` is only **rough**, because it relies on box centres. Next it is improved.

### 3.5 Snapping the court onto the painted lines

The rough court is aligned with the real white lines in the picture (`refine_homography`).
Instead of 6 box centres, hundreds of line pixels are used, which gives a sub-pixel fit.

**1. Make a "white line" mask** (`line_mask`). A pixel counts as a painted line if it is:
- **bright and not coloured** (HSV: brightness >= 150, saturation <= 80), **and**
- **thin and bright**, found with a **top-hat filter**.

  ```
  top-hat = gray image - (gray image after "morphological opening")
  ```
  Opening removes small bright details (like thin lines); subtracting it leaves *only* the
  thin bright details. Large bright areas (a white wall) disappear. The kernel is bigger than
  the line thickness.

**2. Make a distance map.** `cv2.distanceTransform` gives every pixel's distance to the
nearest line pixel. A pixel on a line has distance 0.

**3. Move the court until the lines fit.** Sample thousands of points along the model lines
(`sample_model_points`), project them with `H`, and look up each point's distance in the
distance map. Then `scipy.optimize.least_squares` nudges the 8 numbers of `H` to make those
distances as small as possible:

```
minimise   sum of  distance_to_nearest_line( project(H, model_point) )
         + 0.15 x  distance( project(H, anchor), box_centre )
```

- The second term gently pulls the anchors towards the box centres (weight `ANCHOR_WEIGHT`).
- A **soft-L1 loss** is used so a few bad points do not dominate.
- It runs **twice**, with a wide search band (6% of image height) and then a narrow one
  (2.5%). Only line pixels near where a line should be count, so other white things (shoes,
  shirts, signs) are ignored.

**4. Give it a quality number.**

```
quality = fraction of model-line points that end up within 3 px of a painted line
```

A calibration is only kept if `quality >= 0.50` and `plausible()` is true.

### 3.6 How the court lines are drawn

Drawing a court is just **moving the 8 line segments from court metres into the image** and
drawing straight lines between the moved end points. From `utils/render.py`:

```python
for x1, y1, x2, y2 in SEGMENTS:                       # the 8 court lines, in metres
    a, b = cv2.perspectiveTransform(np.float32([[[x1, y1], [x2, y2]]]), H)[0]
    cv2.line(img, _pt(a), _pt(b), (255, 220, 0), 1, cv2.LINE_AA)   # draw it on the frame
```

Why only the end points? A straight line on the floor stays a straight line in the image
(a homography keeps lines straight), so moving the two ends is enough.

`H` here is **that frame's own matrix** (`frames[i].H` in the JSON), not the single reference
calibration. The React page does the same thing with `frames[i].H`, so the web page and the
exported video use the same data and look the same.

> `calibration.h_court_to_img` in the JSON is only the single reference calibration.
> **Do not use it for drawing.** Use `frames[i].H`.

### 3.7 Combining many frames

One frame can be wrong (a player blocks a corner, a blurry frame). So calibration is done on
**80 frames spread evenly through the video** (`CALIB_FRAMES`, from 2% to 98% of the video).

- The detections are already there from the normal pass, so this costs **no extra model runs
  and no extra video reading**.
- Each good frame is stored as a **keyframe**: its measured `H`, its quality and the camera
  motion for that frame.
- **Consensus:** the median position of every model point over all keyframes is found. A
  keyframe whose lines sit far from the median (more than 6 px for a still camera, 60 px
  for a moving one) is thrown out.
- The rest are merged (`combine()`): for each model point take the **median** of where it
  lands, then fit one `H` to those median positions. A median is not pulled by one bad value
  the way an average is.

The result is the single **reference calibration** `H_cal`.

---

## 4. When the camera moves

The court is **not found once and frozen**. Every analysed frame gets its own court position
in these steps (`utils/analysis.py`):

**1. Follow the camera (optical flow).** Between two analysed frames:
- Pick up to 300 good tracking points on the background (`goodFeaturesToTrack`).
  **Players are masked out**, so only the floor, walls and lines count.
- Track them into the next frame with **Lucas-Kanade optical flow** (`calcOpticalFlowPyrLK`).
- Fit the camera motion to those moves with `estimateAffinePartial2D` + RANSAC. This is a
  **similarity**: only shift (x, y), zoom and rotation (4 numbers):

  ```
  [ s*cos(a)  -s*sin(a)  tx ]
  [ s*sin(a)   s*cos(a)  ty ]
  ```
  A full homography is not used on purpose: the tracked points are mostly court lines in a
  narrow band, which cannot pin down perspective, so a full homography would wander.
- A step is **ignored** (treated as "camera did not move") if fewer than 12 points agree, or
  fewer than 40% of them agree, or it would shift a corner of the image by more than 10% of
  the width.
- This is done on frames shrunk to **half size** (`CAMERA_SCALE`), which is faster.

**2. Chain the steps.** `G` is "how the camera has moved since the first frame". Each new
step is multiplied on:

```
G_t = step_t x G_(t-1)
```

**3. One court per frame.**

```
court position in frame t  =  G_t x H_cal
```

**4. Correct the drift.** Chaining many small steps slowly drifts. The keyframes fix this:
- For each keyframe, compare **where the court corners were measured** to **where the chain
  predicts them** (`G x H_cal`). The difference is a small "correction" per corner.
- The corrections are median-filtered over 5 neighbouring keyframes. A keyframe more than
  8 px away from that median is dropped.
- Between keyframes the corrections are **interpolated** (`np.interp`), so the court is
  steadily nudged back to the truth.

**5. Smooth it.** The four court corners of every frame get a short median filter (5 frames)
then a Gaussian blur (sigma 2 frames), so the lines do not jitter.

**6. Build the final matrix** from the four smoothed corners with
`cv2.getPerspectiveTransform`. This is stored as `frames[i].H`.

**Fixed camera shortcut.** If the camera moved less than 5 px in the whole video, `G` is
just noise, so it is replaced by the identity (no motion). The result is a perfectly steady court.

---

## 5. Finding and tracking the players

**Where is the player on the court?**
1. `vision.pt` gives a box around each `person`.
2. The **foot point** is the middle of the bottom edge of the box.
3. The foot point is converted to **court metres** with `inverse(H)` of that frame.
4. People outside the court area are dropped (spectators, umpire, the other side of the
   net). Two boxes closer than 0.4 m are treated as the same person.

**Which player is which? (`utils/court_tracker.py`)**
Tracking is done on the court in **metres**, not in pixels, which has three benefits: the
speed limit is in real units, camera pans do not matter, and there can be at most
`MAX_PLAYERS` (2) real players, so a lost player's ID can be given back.

- **Matching:** the Hungarian algorithm (`scipy.optimize.linear_sum_assignment`) pairs
  existing players to new detections at the lowest total cost:

  ```
  cost = distance (m) to where the player should be  +  2.0 x shirt colour difference
  ```
  A match is not allowed if the player would have had to run faster than 9 m/s (plus 0.5 m
  of slack).
- **Shirt colour:** a colour histogram (hue / saturation / brightness, 8x3x3 bins) of the
  middle of the player's box is kept per player. Two histograms are compared with the
  **Bhattacharyya distance**:

  ```
  distance = sqrt( 1 - sum( sqrt(p_i x q_i) ) )        # 0 = same, 1 = completely different
  ```
- **Court jumped, not the players:** if nobody matches but all players moved by the same
  offset, the court matrix wobbled. The tracks are shifted by that offset and matched again.
- **Reclaim and inherit:** a player the tight gate missed can be matched to their *last known*
  position with a looser gate. A lost player's ID can be given to someone plausible
  who shows up later. A different-looking shirt (distance above 0.6) is refused.
- **A missing frame is better than a wrong ID:** a third person or a false detection is
  dropped, not given a new ID.
- Tracking uses positions from the camera chain only, so the drift correction cannot
  accidentally change who is who.

**Smoothing and the summary.** Each position is lightly smoothed:

```
alpha = 1 - exp(-dt / tau)        tau = 0.12 s
position = position + alpha x (new - position)
```
A jump faster than 12 m/s is held back as a glitch (unless it keeps happening). The summary
per player contains: distance (m), average speed, peak speed (95th percentile, so one glitch
does not set it) and the share of time in the front / mid / rear third of the court.

---

## 6. How inference is fast

Short version: **do less work, do the work in parallel, and give the heavy work to the GPU.**

### 6.1 Do less work

| Trick | Where | What it does |
|---|---|---|
| **Analyse only some frames** | `frame_interval_for()` in `inference.py` | `interval = round(video_fps / analysis_fps)`. At 30 fps video and `analysis_fps: 10`, every 3rd frame is analysed. 3x less detection. |
| **Skip frames before they cost anything** | `decoding.py` | With GPU decoding, ffmpeg uses `select='not(mod(n,3))'` to throw away frames **before** shrinking and copying to Python. With OpenCV, skipped frames use `grab()`, which is cheaper than a full `read()`. |
| **Shrink frames** | `frames.py` | The shorter side becomes 720 px (`target_size`). Never enlarged. |
| **Small model input** | `config.yaml` | `image_size: 416`. The model works on a small picture. |
| **Calibrate only 80 frames** | `analysis.py` | Court finding reuses detections that already exist. |
| **Camera motion at half size** | `analysis.py` | Optical flow on frames shrunk by 0.5. |
| **Analyse once, export is only drawing** | routes | `/export` replays the stored JSON, with no detection. |
| **Warm up at startup** | `main.py` | A blank test image is run through the model when the server starts. |
| **Fast JSON** | `analysis_routes.py` | `orjson` instead of FastAPI's slow default encoder. |
| **Check hardware once** | `backend.py` | `@lru_cache` means hardware and ffmpeg are tested once. |

### 6.2 Multithreading: the three-thread pipeline

An assembly line is a good picture. If one worker reads, one detects, and one does maths on
the results, all three can work at the same time on **different frames**, instead of each frame
going through every step one after another.

```
 reader thread            main thread                 post thread
 -------------            -----------                 -----------
 decode + shrink    ->    collect a batch,       ->   camera motion,
 (analysed frames         detect on the GPU           court calibration,
  only)                   in ONE call                 shirt colours, JSON rows
        |                       |                            |
        +----- read_queue ------+-------- post_queue --------+
```

- **Reader thread:** decodes the video and shrinks the frames.
- **Main thread:** collects `batch_size` frames (8 on NVIDIA) and runs `vision.pt` once on
  all of them. This is the **GPU stage**.
- **Post thread:** the **CPU stage**. It works on the previous batch while the GPU is already
  detecting the next one, so the GPU never waits for the CPU work.
- **Queues** (`queue.Queue`) connect the stages. A queue has a maximum size, so a fast stage
  that gets too far ahead simply waits. This keeps memory use low.
- **Stop signal:** a shared `stop` event is set when any stage fails, so no thread waits
  forever.
- **Order is kept**, because camera motion depends on frames arriving in order.
- **Locks:** `inference_lock` (the model cannot be used by two threads at once) and
  `analysis_lock` (only one analysis at a time, because the analyzer keeps state and the
  GPU is shared).

**Why do Python threads help here?** Python normally lets only one thread run Python code at a
time (the GIL). But here, the slow work is **not Python**: OpenCV and NumPy release the GIL
while they work, GPU calls spend their time waiting for the GPU, and ffmpeg is a separate
program. So the threads really do overlap.

### 6.3 Using the GPU and the CPU well

**The GPU does the heavy, repeated work:**

| Step | NVIDIA | Intel Arc | If the GPU can't |
|---|---|---|---|
| 1. Decode | ffmpeg NVDEC | ffmpeg Quick Sync (QSV) | OpenCV on the CPU |
| 2. Resize | `scale_cuda` (on the GPU) | `vpp_qsv` (on the GPU) | OpenCV on the CPU |
| 3. Detect | PyTorch CUDA or a TensorRT engine, FP16, **batched** | OpenVINO model, one frame per call | PyTorch on the CPU |
| 4. Encode (export) | `h264_nvenc` | `h264_qsv` | `libx264` on the CPU |

Because decode **and** resize happen on the GPU, only the small, already-shrunk frame is
copied to the CPU. That copy would otherwise be big and slow.

**Tricks used for detection:**
- **Batching:** one call with 8 frames is much faster than 8 calls with 1 frame, because the
  fixed cost of starting a GPU job is paid once.
- **FP16 (half precision):** numbers use 16 bits instead of 32, so the GPU is faster with
  almost the same accuracy.
- **TensorRT:** converts the model into an engine made for the exact GPU. An engine only works
  with the batch size and image size it was exported with. If a batch is smaller than that
  (the end of the video), it is **padded with copies of the last frame** and the extra results
  are thrown away. If the engine fails to load, the code **falls back to the normal model**.
- **OpenVINO:** the same idea for Intel GPUs. One frame per call for now.
- **Automatic choice** (`select_backend`): NVIDIA first, then Intel GPU, then CPU. If a
  piece is missing it falls back and prints why.

**The CPU does the clever, branching work** the GPU is not good at: camera motion, court
calibration, tracking, building the JSON, running the web server.

### 6.4 Background jobs inside the CPU stage

The post thread must not become the slowest stage, so it hands work to small thread pools:

- **Camera motion** (`camera_threads: 2`): the motion between frame *n* and *n+1* does not
  depend on any other pair, so the frames of one batch are done **in parallel**. Only the final
  chaining `G_t = step_t x G_(t-1)` is done in order, and that is just a matrix multiplication.
- **Court calibration** (`calibration_threads: 2`): each of the 80 calibration frames is
  sent to a **background thread** the moment it is available. The main pass never waits for it.
  Everything is collected at the end in `finish()`.
- **Heavy work after the pass:** tracking and building the JSON need the final calibration, so
  they run once, at the end (`finish()`).

### 6.5 Export is fast too

`/export` uses a second three-thread pipeline (`utils/pipeline.py`):

```
 reader thread           main thread                 writer thread
 -------------           -----------                 -------------
 decode + shrink   ->    draw the stored JSON   ->   send frames to ffmpeg
                         onto each frame             (encoding, NVENC when available)
```

- **No model runs.** `ReplayAnalyzer` only looks up each frame in the JSON.
- **Encoding is a separate ffmpeg process.** Raw frames are written into ffmpeg through a
  pipe (`FFmpegWriter`), and ffmpeg writes a browser-ready H.264 MP4 directly
  (`+faststart`). There is no second "convert for the browser" step.
- **Cached overlay drawing** (`frames.py`): a drawing is rendered once on a **black** canvas
  and once on a **white** canvas. Comparing the two shows both the colour and the
  transparency of every drawn pixel. Only those pixels are stored, and blending onto a frame
  touches only them:

  ```
  new_pixel = old_pixel x (keep / 255) + drawn_colour
  ```
  This is much cheaper than redrawing text and boxes on every frame.
- **Unreadable frames** are replaced with the previous frame so the video keeps its length.
- If the encoder is listed but does not really work (no driver), `encoder_works()` tests it
  with a few blank frames and falls back to the next one.

### 6.6 Finding the slowest stage

The assembly line is only as fast as its **slowest worker**:

```
speed of the pass  =  the slowest of ( decoding , GPU detection , CPU post stage )
```

Set `debug.profile: true` in `config.yaml`. After every `/analysis`, the console prints how
long each stage was busy and which one limits the speed, for example:

```
reader thread    decode/grab ... | downscale ... | blocked on full queue ...
detect thread    waiting for frames ... | detect ... | blocked on CPU stage ...
post thread      analyzer.process ... | idle, waiting for GPU ...
-> the detect thread spends most of its time on: detection (model / GPU)
```

How to read it: if the detect thread is mostly **waiting for frames**, decoding is the limit.
If it is mostly **detecting**, the GPU is the limit. If it is mostly **blocked on the CPU stage**,
the CPU post stage is the limit.

---

## 7. Key technologies at a glance

| Outcome | Technology | How (in one line) |
|---|---|---|
| Find court markings and players | **YOLO** (`vision.pt`) | Draws labelled boxes on each frame |
| Decide which marking is which | **Layout rules + cross product**, then **search scored by line fit** | Left/right from a cross product; otherwise try every labelling and keep the best fit |
| Put the court on the image | **Homography** (`cv2.findHomography`, RANSAC) | One 3x3 matrix converts court metres <-> image pixels |
| Find the white lines | **HSV threshold + top-hat filter** | Keeps only bright, thin, non-coloured pixels |
| Snap the court onto the lines | **Distance transform + least squares** (`scipy`) | Moves `H` until the model lines sit on the line pixels |
| Draw the court lines | **`cv2.perspectiveTransform` + `cv2.line`** | Move the 8 line end points into the image, draw straight lines |
| Ignore bad frames | **Median + consensus check** | A median is not pulled by one bad value |
| Follow a moving camera | **Optical flow (Lucas-Kanade) + similarity fit + RANSAC** | Tracks background points and chains the motion |
| Fix camera drift | **Keyframe corner corrections, interpolated** | Pulls the court back to the measured position between keyframes |
| Player position in metres | **Foot point + inverse homography** | Bottom-middle of the box, mapped onto the court |
| Stable player IDs | **Hungarian algorithm + shirt histograms (Bhattacharyya)** | Matches by distance in metres plus colour similarity |
| Fast detection on NVIDIA | **Batching, FP16, TensorRT, NVDEC, `scale_cuda`** | Many frames per call, smaller numbers, GPU decode and resize |
| Fast detection on Intel | **OpenVINO, Quick Sync (QSV)** | Model and video work on the Intel GPU |
| Overlap the work | **Python threads + bounded queues + stop event** | Reader, GPU and CPU stages run at the same time |
| Fast export | **Stored JSON + ffmpeg pipe + NVENC + cached overlays** | No detection, and encoding runs in a separate process |
| Web API | **FastAPI + Uvicorn + orjson** | Routes, server and fast JSON |

---

# Frontend

This section explains the website: what each file does, how the video, court lines, players,
mini court and heatmap are drawn from the JSON, and the key tricks behind them.

## Contents
1. [The big picture](#f1-the-big-picture)
2. [What each frontend file does](#f2-what-each-frontend-file-does)
3. [How the pages work together](#f3-how-the-pages-work-together)
4. [Talking to the backend](#f4-talking-to-the-backend)
5. [The progress bar](#f5-the-progress-bar)
6. [How the video, court lines and players are drawn](#f6-how-the-video-court-lines-and-players-are-drawn)
7. [The court map and the heatmap](#f7-the-court-map-and-the-heatmap)
8. [Layout tricks](#f8-layout-tricks)
9. [Exports](#f9-exports)
10. [The pixel-art look](#f10-the-pixel-art-look)
11. [Key technologies at a glance](#f11-key-technologies-at-a-glance)

---

## F1. The big picture

The frontend is a **React** app (made with Vite). It does three things:

1. **Upload** (`/`): the person picks one or more videos or images.
2. **Analyse** (`/analysis`): the video is sent to the backend. The backend answers with ONE big
   JSON file (court position for every analysed frame, boxes, players in metres, summary).
3. **View the results**: the page plays the **original video from the person's own computer** and
   draws everything on top of it from the JSON.

```
 Upload page  --(files kept in shared memory)-->  Analysis page
                                                       |
                                    POST /analysis (video)  ->  backend
                                    <-  JSON (the whole analysis)
                                                       |
                       local video  +  JSON  ->  canvases draw the overlay,
                                                 court map, heatmap, stats
```

Two ideas run through everything:

- **The video never comes back from the server.** The browser plays the file the person chose
  (through a temporary local URL). Only the small JSON is downloaded. This is fast and uses no
  extra bandwidth.
- **Everything on screen is drawn from the JSON.** The backend did the hard thinking. The
  frontend only looks up "what was true at this video time?" and draws it.

---

## F2. What each frontend file does

| File | What it does (simple version) |
|---|---|
| `main.jsx` | The entry point. Wraps the app in the shared file memory (`FileProvider`) and the router, then defines two pages: `/` (Upload) and `/analysis` (Analysis). |
| `FileContent.jsx` | The shared memory (React Context). Holds the **uploaded files** and the **analysis results** (`file id -> JSON`). Because both pages read it, leaving the Analysis page and coming back shows the saved result instead of re-running the analysis. |
| `api.js` | Small shared helpers: the backend address (`API_URL`), readable messages for video errors (`MEDIA_ERRORS`), and `errorFromResponse`, which pulls the real error message out of the backend's reply (FastAPI sends `{ detail }`). |
| `Upload.jsx` + `Upload.css` | Page 1. Drag and drop or browse for JPG / PNG / MP4, list and remove files, and a "Start Analysis" button. Also has the animated title and a small Marina Bay Sands rocket easter egg. |
| `AnalysisShell.jsx` | The frame around the Analysis page: sky, clouds, bushes, header (back button, backend status light, logo, GitHub link) and the green "curtain" that covers the screen for the results. Also contains `VideoThumb` (video thumbnails). |
| `Analysis.jsx` | The main file. The video list, the Analyse button, the progress bar, and the whole results view (video overlay, court map, heatmap, stats, exports). |
| `Analysis.css` | Styles for the analysis page frame: header, list, buttons, progress bar. Every class starts with `ga-`. |
| `Results.css` | Styles for the results view: the grass curtain, the two pages, the cards, the draggable divider, responsive layout. Loaded after `Analysis.css`. |
| `pixelArt.js` | Draws all the pixel art (sun, clouds, bushes, racket, rocket) **with code**, so no image files are needed. |
| `index.css` | A tiny reset (removes default margins, makes the page full size). |

---

## F3. How the pages work together

### Upload page (`Upload.jsx`)
- **Accepting files:** only `jpg`, `jpeg`, `png` and `mp4` are kept. Each file gets a random id
  (`crypto.randomUUID()`) and a preview URL (`URL.createObjectURL`).
- **Cleaning up:** preview URLs use memory, so they are released (`URL.revokeObjectURL`) when a
  file is removed or the page is left.
- **Title flight:** when "Start Analysis" is pressed, the big "Goodminton" title **flies to the
  small logo spot** in the Analysis header before the page changes. It is the Web Animations API
  (`element.animate`) moving and shrinking the title:

  ```
  scale = target font size / current font size
  dx = (screen centre x) - (title centre x)
  dy = (header y)        - (title centre y)
  ```
- **Clouds carry on:** the upload page tells the next page how many seconds the clouds have been
  drifting (through the router state), and the next page starts its cloud animation **that far
  in** (`animationDelay = start delay - seconds drifted`). So the clouds do not jump.
- **Easter egg:** clicking Marina Bay Sands makes the rooftop boat grow an engine, fly off the
  left edge, come back from the right and land. It is a hand-timed list of keyframes.
- `handlePoseEstimation` navigates to `/pose_estimation`, but no such route exists yet, so it is
  unused for now.

### Analysis page (`Analysis.jsx` + `AnalysisShell.jsx`)
The page has **two modes**:

1. **List mode:** shows each uploaded video with a thumbnail and an **Analyse Video** button. If a
   result already exists, there is also **View results** and the button says **Analyse again**.
2. **Results mode:** a green "curtain" slides up from the bottom and covers the screen. After
   the cover is done, the results fade in on top of it. The back button lowers it again.

Timing (so the results appear exactly when the green finishes covering):

```
COVER_MS = 1000   (grass slide is 1.2 s in CSS, results appear a little before it ends)
LEAVE_MS = 380    (results fade out, then the grass slides down)
```
If the person has "reduce motion" turned on in their system, these delays become 0.

**Backend status light.** The header shows a small light and a message:
`checking backend...`, `can connect to backend port`, or `womp womp cannot connect to backend`.
- Every 8 seconds the page makes a tiny request to the backend (`fetch` with `mode: "no-cors"`,
  4-second time limit through `AbortController`). Any answer means "connected". Only a
  network failure means "down".
- The check **pauses while a video is being analysed** (the server may be too busy to answer, and
  a red light would be misleading) and while the results are shown.

### Results mode: two snapping pages
- **Page 1 (Live analysis):** court map on the left, video + heatmap on the right.
- **Page 2 (Player stats):** summary numbers, per-player cards, export buttons.
- The pages **snap** into place only when the stats page fits on one screen. A `ResizeObserver`
  measures this and switches the `is-snap` class on or off. (A snap page taller than the screen
  would keep pulling you back to its top.)
- Small dots on the right edge show which page you are on, and let you jump between them.

---

## F4. Talking to the backend

All calls use the browser's `fetch` with `FormData`:

| Call | Sent | Received |
|---|---|---|
| `POST /analysis` | the video file + a `job_id` | the analysis JSON |
| `GET /analysis/progress/{job_id}` | nothing | `{ phase, done, total }` |
| `POST /export` | the video + the JSON **as a file** + 4 layer switches | the annotated MP4 |

Good to know:
- **The JSON goes up as a file part, not a text field.** Plain form fields are limited to about
  1 MB, and the analysis JSON is much bigger. The page wraps it in a `Blob` and gives it a
  file name (`analysis.json`).
- **Readable errors.** `errorFromResponse` reads the backend's `detail` message. If the browser
  only says `Failed to fetch`, the page shows a longer hint: check the backend is running, look
  at the backend terminal, and check CORS in `main.py` (the browser hides real errors that come
  back without CORS headers).
- **Results are kept** in `FileContent.jsx` through `saveResult`, so they survive leaving the page.

---

## F5. The progress bar

The analysis is **one long request**, so the page cannot learn the progress from it. Instead:

1. Before sending the video, the page makes a random `job_id` (`crypto.randomUUID()`) and sends it
   with the video.
2. While the request runs, a timer (`setInterval`) asks `GET /analysis/progress/{job_id}` **every
   0.5 seconds**.
3. The backend answers from a small in-memory notebook (`progress.py`). This is a quick lookup,
   so it **does not slow down the analysis**.
4. When the request finishes (or fails), the timer is stopped in a `finally` block.

How the bar looks for each phase:

| Backend phase | Bar | Text |
|---|---|---|
| (no answer yet) | sweeping bar (length unknown) | `Uploading video...` |
| `queued` | sweeping bar | `Waiting for another analysis to finish...` |
| `inferring` | **filling bar**, `pct = done / total x 100` | `Analysing video... 120 / 600 frames inferred` + percent |
| `finishing` | full, pulsing green | `Inference done. Tracking players and mapping the court...` |

The bar is drawn with a CSS variable (`--p`) and a repeating gradient in 8-pixel stripes, so it
looks like a pixel bar. It moves in steps (`steps(6)`) instead of smoothly, on purpose.

---

## F6. How the video, court lines and players are drawn

This is the heart of the frontend. The video is a normal `<video>` element. On top of it sits a
**transparent `<canvas>`** (`VideoOverlay`) that draws the court lines, boxes and players.

### The canvas is the size of the analysed frame
The JSON stores every box in **pixels of the analysed frame** (for example 1280 x 720 after the
backend shrank the video). So the canvas is created at exactly `frame_size`, and CSS stretches it
over the video. The browser scales the video and the canvas **together**, so a box in the JSON
always lands on the right spot, at any window size.

Line widths and text sizes are multiplied by `unit = frame height / 720`, so they look the
same whatever the video resolution.

### Staying in time with the video
```
every screen refresh (requestAnimationFrame):
    time = video.currentTime
    if time is the same as last time  ->  do nothing   (paused: no wasted work)
    otherwise: clear the canvas and redraw everything for this time
```
Redrawing only when the time changed means pausing, scrubbing and playing all work, with no
extra code for each case.

### Finding the right data for this moment
The backend analysed only a few frames per second (about 10), but the screen refreshes about
60 times per second. So for every refresh the page needs to answer: *"what was true at exactly
this time?"*

**Step 1: find the frame (binary search).** `findRecord` finds the last analysed frame with
`t <= time`. The frames are sorted by time, so it halves the search range every step:

```
lo = 0, hi = last index
while lo <= hi:
    mid = (lo + hi) >> 1
    if frames[mid].t <= time:  answer = mid; lo = mid + 1
    else:                      hi = mid - 1
```
That is about 10 steps for 1000 frames, instead of looking at every frame.

**Step 2: blend between two frames (linear interpolation).** Between analysed frame `a` and the
next frame `b`:

```
k = (time - a.t) / (b.t - a.t)        # 0 at a, 1 at b
value = a.value + (b.value - a.value) x k
```
This is used for:
- **the court matrix** `H` (all 9 numbers, then divided by `H[8]` so the last one is 1 again), so
  the court lines **glide** with the video instead of jumping 10 times a second,
- **player positions** (`x`, `y`) and **player boxes**. Players are matched between the two
  frames by their `id`.

**Safety rule:** if two analysed frames are more than `MAX_GAP_S = 1.0` second apart (for
example nobody was tracked), the page does **not** blend or hold anything across that gap.
The old value is not kept alive; the player simply disappears until they are tracked again.

> The web page blends between frames, so it looks smoother than the exported MP4. The export
> draws each analysed frame's data and holds it until the next analysed frame (see the Backend
> section).

### Drawing the court lines (the same maths as the backend)
The page has the same 8 court lines in metres (`COURT_LINES`, same numbers as `SEGMENTS` in
`court.py`). To draw them it moves each line's two end points into the image with the homography
and draws a straight line between them:

```js
function project(H, x, y) {
    const w = H[6] * x + H[7] * y + H[8];
    return [ (H[0] * x + H[1] * y + H[2]) / w,
             (H[3] * x + H[4] * y + H[5]) / w ];
}
```
This is the same formula as the 3x3 matrix multiplication in the Backend section, written out
by hand. `H` is `frames[i].H` blended for this exact moment. Points that come out as
`NaN` or infinity are skipped.

### Drawing the detections
For each detection `[class, confidence, x1, y1, x2, y2]` of the latest analysed frame:
- a box in a **colour chosen by class** (`DET_COLOURS[class % 6]`),
- a label like `person 0.87` on a **solid coloured chip**, with black text, placed above the box
  (or inside the box at the top if there is no room above it).

### Drawing the players
- A coloured box (colour from the player id, **the same palette as the exported video**).
- The **foot point**: the middle of the bottom edge of the box, drawn as a yellow dot with a black
  ring.
- A label `P1  2.31, 4.05 m` (id and court position in metres), outlined in black so it can be
  read on any background.

### Three switches
**Detections**, **Players** and **Court lines** are toggle buttons above the video. They simply
re-run the drawing code with that layer turned on or off. The same switches are sent to
`/export`, so the exported video matches what you see.

### Full screen
The browser's built-in full screen would show only the bare `<video>` and **lose the overlay**.
So the native button is turned off (`controlsList="nofullscreen"`) and a custom **FULL** button
puts the wrapper (video + canvas together) into full screen. In full screen the box is
stretched to fill the screen (`aspectRatio: auto`) and the video is `object-fit: contain`, so
the overlay still lines up. On an iPhone, only the bare video can go full screen, so the
overlay is not shown there.

---

## F7. The court map and the heatmap

Both are drawn on small canvases straight from the JSON, in **metres**.

### Court map (`MiniCourt`)
A top-down view of the half court with the net at the top and a dot for each player. It follows
the video: it reads the video's current time and draws where each player was at that moment.

**Converting metres to canvas pixels:**
```
pixel x = (x + pad) x S
pixel y = (y + pad) x S        S = 90 pixels per metre, pad = 0.45 m of margin
```

Details:
- **The empty court is painted once** on a hidden canvas, then copied onto the visible canvas
  every refresh with `drawImage`. This is much cheaper than redrawing grass stripes and lines
  60 times a second.
- **Tails:** `trailsUntil` walks backwards through the frames for the last `TRAIL_SECONDS = 1.5`
  seconds and draws a faded line along each player's recent path.
- **Players outside the drawing** (for example a bit past the baseline) are pinned to the edge
  with `clamp(value, min, max)` instead of disappearing.
- The pixel font may load after the first draw, so the base is **repainted once the font is
  ready** (`document.fonts.ready`).

### Heatmap (`CourtHeatmap`)
It shows where one chosen player spent time, using the whole video.

1. Cut the court into squares of `HEAT_CELL = 0.25 m` (that is 25 x 27 squares).
2. Go through **every analysed frame**. For the chosen player, work out which square they stood
   in and add 1 to that square:
   ```
   column = floor(x / 0.25)      row = floor(y / 0.25)
   ```
3. Find the biggest count (`max`).
4. Colour each square by **how busy it is compared with the busiest square**:
   ```
   t = sqrt(count / max)             # 0 .. 1
   ```
   The **square root** is on purpose: without it, one very busy spot would make every other
   spot look empty. With it, lightly visited areas stay visible.
5. `t` picks a colour on a ramp **cyan -> amber -> pink** (blending between the two nearest
   stops) and an opacity:
   ```
   opacity = 0.25 + 0.7 x t
   ```
6. The court lines are painted on top, so you can read the heatmap against the court.

Next to the heatmap are the player's **distance, average speed, peak speed** (from the
backend's `summary`) and a **Front / Mid / Rear bar**. That bar is three coloured blocks whose
widths are set directly by the fractions from the backend (`flexGrow = share`), so no maths is
needed on the page.

---

## F8. Layout tricks

- **Draggable divider.** A thin dashed line between the court map and the right column can be
  dragged (Pointer Events with `setPointerCapture`, so the drag keeps working if the mouse
  leaves the line). The new split is worked out from the mouse position, and kept between 30%
  and 68%:
  ```
  split = clamp( (mouseX - gridLeft - gutter/2) / (gridWidth - gutter), 0.30, 0.68 )
  ```
  The CSS grid then uses `split` and `1 - split` as the two column sizes (`fr` units). It can also
  be moved with the arrow keys (Shift = bigger steps), `Home`, `End`, and reset with
  double-click or `Enter`.
- **"Largest rectangle that fits" boxes.** The video, court map and heatmap must keep their shape
  and never be squashed. The CSS uses **container queries**: the available space is a "container"
  (`container-type: size`), and the box takes
  ```
  height = min( container height , container width / aspect ratio )
  width  = height x aspect ratio
  ```
  So it is always the biggest box of the right shape that fits.
- **Responsive.** Under 980 px wide the layout becomes **one column** (video, court map,
  heatmap) at natural sizes, the divider and scroll hints are hidden. Under 720 px the page
  dots are hidden. Under 480 px things get smaller again.
- **Reduced motion.** If the system asks for less motion, the animations and transitions are
  switched off (`prefers-reduced-motion`).

---

## F9. Exports

On the stats page there are three buttons:

| Button | What happens |
|---|---|
| **Annotated video (.mp4)** | Sends the video and the JSON to `POST /export` with the three layer switches. The server draws the stored data onto the video (**no detection is run again**) and sends the MP4 back. The button shows `Rendering video...` and is disabled meanwhile. An empty reply is treated as an error. |
| **Positions (.csv)** | Built **in the browser**: one line per player per analysed frame: `frame,time_s,player_id,x_m,y_m`. |
| **All data (.json)** | The whole analysis JSON, nicely indented. |

All three use the same helper, `saveBlob`: wrap the data in a `Blob`, make a temporary URL
(`URL.createObjectURL`), click a hidden download link, and release the URL **10 seconds
later**. Waiting is on purpose: some browsers cancel a download if its URL is released
immediately.

The "Heatmap" button on each player card scrolls back up to page 1 and selects that player.

---

## F10. The pixel-art look

All the art is made **in code** (`pixelArt.js`), so the project needs no image files.

1. Each sprite is a tiny grid (for example 26 x 26 cells). One cell = one art pixel.
2. The grid is drawn into a `<canvas>` and turned into a PNG **data URL** (`canvas.toDataURL`).
3. CSS scales it up with `image-rendering: pixelated`, so the edges stay sharp at any size.
4. `getPixelArt()` builds everything once and **caches** it.

How some shapes are made:
- **Racket and shuttlecock:** the racket is tilted exactly 45 degrees, so every line is a clean
  pixel diagonal. For each cell, its position is rotated into racket coordinates
  (`u` along the racket, `v` across it), and an **ellipse equation** decides if it is frame,
  strings or empty:
  ```
  t = dx - dy,  s = dx + dy,  u = t / sqrt(2),  v = s / sqrt(2)
  r = sqrt( (u / A)^2 + (v / B)^2 )
  frame if 0.78 <= r <= 1,   strings if r < 0.78 (every 4th diagonal)
  ```
- **Clouds and bushes:** a row of overlapping ellipses ("blobs") with random sizes. Bushes wrap
  around the left and right edge so the strip **tiles without a seam**. Colour depends on how
  deep a cell is below the top edge (light on top, dark further down), with an outline around
  the edge.
- **Random but repeatable:** a tiny seeded random generator (`mulberry32`) is used, so the art
  looks the same every time the page loads.
- **Fonts:** `Press Start 2P` (titles and buttons) and `VT323` (body text), loaded from Google
  Fonts.
- **Colours** are CSS variables on the page root (`--cyan`, `--pink`, `--navy`, ...), and the
  notched "pixel border" on boxes is made with stacked `box-shadow`s (one shadow per side).

---

## F11. Key technologies at a glance

| Outcome | Technology | How (in one line) |
|---|---|---|
| App and pages | **React + Vite + react-router-dom** | Two pages (`/` and `/analysis`), fast dev server |
| Keep files and results between pages | **React Context** (`FileContent.jsx`) | One shared store that both pages read |
| Play the video without downloading it back | **`URL.createObjectURL`** | The browser plays the local file through a temporary URL |
| Send video and get the analysis | **`fetch` + `FormData`** | Video up, JSON down |
| Send a big JSON to the export | **`Blob` as a file part** | Avoids the ~1 MB form field limit |
| Live progress bar | **Polling every 0.5 s + a random `job_id`** | Backend keeps progress in memory, page asks for it |
| Overlay on the video | **Canvas 2D + `requestAnimationFrame`** | Redraws only when `video.currentTime` changes |
| Court lines in the right place | **Homography maths in JS** (`project`) | Same 3x3 matrix as the backend, applied to the line end points |
| Smooth motion between analysed frames | **Binary search + linear interpolation** | Find the frame, blend the court matrix, positions and boxes |
| Court map | **Offscreen base canvas + `drawImage`** | Paint the court once, copy it each refresh, draw dots and tails |
| Heatmap | **25 x 27 grid + square-root scaling + colour ramp** | Count time per 0.25 m square, show it cyan -> amber -> pink |
| Resizable layout | **CSS Grid + Pointer Events + container queries** | Drag the divider; boxes always keep their shape |
| Full screen with the overlay | **Fullscreen API on a wrapper** | Video and canvas go full screen together |
| Downloads | **`Blob` + temporary URL** | CSV and JSON are built in the browser |
| Animations | **Web Animations API + CSS transitions** | Title flight, rocket, grass curtain |
| Pixel art without image files | **Canvas -> PNG data URL, `image-rendering: pixelated`** | Sprites are drawn from equations and cached |