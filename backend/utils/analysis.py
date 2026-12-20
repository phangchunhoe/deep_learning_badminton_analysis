# utils/analysis.py
"""Everything the video needs, computed in ONE pass over the video.

While the frames go through vision.pt (see utils/inference.py), the Analyzer
    1. keeps the detections of every analysed frame (boxes, classes, confidences; only those
       above DISPLAY_CONFIDENCE go into the JSON),
    2. tracks the player boxes with ByteTrack (stable ID per player, pixel space),
    3. follows the camera motion between analysed frames (optical flow on the background,
       computed at half resolution, the frames of one batch in parallel),
    4. calibrates the court on ~CALIB_FRAMES evenly spaced frames, using the detections that
       are already there (no extra inference, no extra video reading), in BACKGROUND THREADS
       so the pass never waits for it. Each calibration is stored in the reference view
       (the first analysed frame).
When the pass is over, finish() collects the calibration jobs, combines them, builds one
court->image matrix PER FRAME (camera motion * reference calibration), projects every tracked
foot point (midpoint of the bottom edge of the box) to court metres, smooths the tracks and
returns one JSON-ready dict. The frontend draws everything from that dict, and the export
endpoint (utils/render.py) draws the same data onto the video.
"""

import math
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from ultralytics.trackers import BYTETracker
from ultralytics.utils import IterableSimpleNamespace

from config import CALIBRATION_THREADS, CAMERA_THREADS, DISPLAY_CONFIDENCE
from utils import pose_config as cfg
from utils.backend import batch_size, predict_frames
from utils.court import (ANCHOR_WORLD, COURT_WIDTH, HALF_LENGTH, CalibrationError, _norm,
                         assign_anchors, coarse_homography, combine, court_zone,
                         detections_from_result, plausible, refine_homography)

# One analysis at a time: the tracker keeps state between frames and the GPU is shared.
analysis_lock = threading.Lock()

# Camera motion is estimated on frames shrunk by this factor (court calibration still refines
# against the full-resolution lines). _S maps full-resolution pixels to the shrunk ones.
CAMERA_SCALE = 0.5
_S = np.diag([CAMERA_SCALE, CAMERA_SCALE, 1.0])
_S_INV = np.linalg.inv(_S)


class _Detections:
    """The three things BYTETracker.update() reads from detections: conf, xywh and cls."""

    def __init__(self, xyxy, conf, cls):
        self.xyxy = xyxy
        self.conf = conf
        self.cls = cls
        self.xywh = np.stack([(xyxy[:, 0] + xyxy[:, 2]) / 2, (xyxy[:, 1] + xyxy[:, 3]) / 2,
                              xyxy[:, 2] - xyxy[:, 0], xyxy[:, 3] - xyxy[:, 1]], axis=1)

    def __len__(self):
        return len(self.conf)

    def __getitem__(self, idx):
        return _Detections(self.xyxy[idx], self.conf[idx], self.cls[idx])

    @property
    def xywhr(self):
        return self.xywh


def _make_tracker(frame_rate):
    fps = max(1, int(round(frame_rate)))
    args = IterableSimpleNamespace(
        tracker_type="bytetrack",
        track_high_thresh=cfg.TRACK_HIGH_THRESH,
        track_low_thresh=cfg.TRACK_LOW_THRESH,
        new_track_thresh=cfg.NEW_TRACK_THRESH,
        track_buffer=cfg.TRACK_BUFFER,
        match_thresh=cfg.MATCH_THRESH,
        fuse_score=True,
        fps=fps
    )
    # Positional on purpose: the keyword is `frame_rate` in older Ultralytics and `fps` in newer ones
    try:
        return BYTETracker(args)
    except TypeError:
        return BYTETracker(args, fps)


def _arrays(result):
    """(xyxy, conf, cls) of one vision.pt result as numpy arrays (possibly empty).
    ONE GPU->CPU transfer: boxes.data is [x1, y1, x2, y2, conf, cls] per row."""
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return np.empty((0, 4)), np.empty(0), np.empty(0, int)
    d = boxes.data.cpu().numpy().astype(float)
    return d[:, :4], d[:, 4], d[:, 5].astype(int)


class _Smoother:
    """Light smoothing per player, and a guard against impossible jumps."""

    def __init__(self, fps):
        self.fps = fps
        self.state = {}

    def __call__(self, track_id, x, y, index):
        state = self.state.get(track_id)
        if state is None:
            self.state[track_id] = {"x": x, "y": y, "index": index, "bad": 0}
            return x, y

        dt = max((index - state["index"]) / self.fps, 1e-3)
        if math.hypot(x - state["x"], y - state["y"]) / dt > cfg.MAX_SPEED_MPS:
            state["index"] = index
            state["bad"] += 1
            if state["bad"] < 3:                 # hold the last position through a glitch
                return state["x"], state["y"]
            state.update(x=x, y=y, bad=0)        # it keeps happening: accept the new position
            return x, y

        alpha = 1.0 - math.exp(-dt / cfg.SMOOTH_TAU)
        state["x"] += alpha * (x - state["x"])
        state["y"] += alpha * (y - state["y"])
        state.update(index=index, bad=0)
        return state["x"], state["y"]


class Analyzer:
    """Plugs into utils.inference.run_inference (batch_size, start, detect, process)."""

    def __init__(self, total_frames):
        self.batch_size = batch_size            # vision.pt detects several frames per call on NVIDIA
        self.total_frames = total_frames
        self.fps = 30.0
        self.frame_interval = 1
        self.class_names = []
        self.tracker = _make_tracker(30)

        self._class_ids = None                  # class ids of the players (found on first use)
        self._frame_shape = None                # shape of the processed (downscaled) frames
        self._rows = []                         # one per analysed frame, still in pixel space
        self._calib_frames = set()              # frame numbers used for the court calibration
        self._calib_jobs = []                   # futures of the background calibrations
        self._candidates = []                   # (quality, reference-view homography) per good calibration frame
        self._tried = 0
        self._assigned = 0

        # Camera motion: _G maps reference-view pixels -> pixels of the current frame
        self._prev_small = None                 # previous analysed frame, grey and shrunk
        self._G = np.eye(3)

        # Background work. OpenCV / NumPy release the GIL in their heavy calls, so threads help.
        self._calib_pool = ThreadPoolExecutor(max_workers=CALIBRATION_THREADS,
                                              thread_name_prefix="calibration")
        self._camera_pool = (ThreadPoolExecutor(max_workers=CAMERA_THREADS,
                                                thread_name_prefix="camera")
                             if CAMERA_THREADS > 1 else None)

        self.timings = defaultdict(float)       # seconds per stage, see report()

    def close(self):
        """Stop the worker threads (safe to call more than once, also after an error)."""
        for pool in (self._calib_pool, self._camera_pool):
            if pool is not None:
                pool.shutdown(wait=False, cancel_futures=True)

    # --- camera motion ------------------------------------------------------------------

    @staticmethod
    def _to_small(frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.resize(gray, None, fx=CAMERA_SCALE, fy=CAMERA_SCALE, interpolation=cv2.INTER_AREA)

    @staticmethod
    def _motion(args):
        """Motion of the background from `prev` to `cur` (both grey and shrunk), as a matrix
        between FULL-resolution pixels, or None if it could not be estimated.
        Players are masked out, so only the background (court lines, floor, walls) counts."""
        prev, cur, player_xyxy = args
        mask = np.full(prev.shape, 255, np.uint8)
        for x1, y1, x2, y2 in (player_xyxy * CAMERA_SCALE).astype(int):
            cv2.rectangle(mask, (x1, y1), (x2, y2), 0, -1)
        p0 = cv2.goodFeaturesToTrack(prev, 300, 0.01, 6, mask=mask)
        if p0 is None or len(p0) < 12:
            return None
        p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, cur, p0, None)
        ok = st.ravel() == 1
        if ok.sum() < 12:
            return None
        Gs, _ = cv2.findHomography(p0[ok], p1[ok], cv2.RANSAC, 1.5)   # 1.5 px here = 3 px full-res
        if Gs is None:
            return None
        step = _S_INV @ Gs @ _S
        return step / step[2, 2]

    def _camera_batch(self, frames, player_boxes):
        """Return G (reference view -> frame) for every frame of the batch.

        The frame-to-frame motions are independent of each other, so they are computed in
        parallel; only the chaining (G_t = step_t @ G_{t-1}) is sequential."""
        mapper = self._camera_pool.map if self._camera_pool is not None else map
        smalls = list(mapper(self._to_small, frames))
        prevs = [self._prev_small] + smalls[:-1]

        jobs = [(p, c, b) for p, c, b in zip(prevs, smalls, player_boxes) if p is not None]
        steps = iter(list(mapper(self._motion, jobs)))

        out = []
        for p in prevs:
            if p is not None:
                step = next(steps)
                if step is not None:
                    self._G = step @ self._G
            out.append(self._G.copy())
        self._prev_small = smalls[-1]
        return out

    # --- inference pass interface --------------------------------------------------------

    def start(self, fps, frame_interval):
        self.fps = float(fps)
        self.frame_interval = int(frame_interval)
        # The tracker only sees the analysed frames, so give it that rate
        self.tracker = _make_tracker(self.fps / self.frame_interval)

        # Calibrate on evenly spaced analysed frames
        analysed = max(1, -(-self.total_frames // self.frame_interval))
        picks = np.linspace(0.02, 0.98, cfg.CALIB_FRAMES) * (analysed - 1)
        self._calib_frames = {int(round(p)) * self.frame_interval for p in picks}

    def detect(self, frames):
        return predict_frames(frames)           # ONE batched vision.pt call (GPU)

    def process(self, frames, indices, results):
        """CPU stage for one batch. Tracking is sequential (the tracker has state), the camera
        motion of the batch runs in parallel, calibration is handed to background threads."""
        t0 = time.perf_counter()
        parsed = []
        for frame, result in zip(frames, results):
            if self._frame_shape is None:
                self._frame_shape = frame.shape
                names = result.names
                self.class_names = ([str(names.get(i, i)) for i in range(max(names) + 1)]
                                    if names else [])

            xyxy, conf, cls = _arrays(result)
            tracks = self._track(xyxy, conf, cls, result.names, frame)
            players = xyxy[np.isin(cls, self._player_class_ids(result.names))]
            parsed.append((xyxy, conf, cls, tracks, players))
        t1 = time.perf_counter()

        Gs = self._camera_batch(frames, [p[4] for p in parsed])
        t2 = time.perf_counter()

        for frame, index, result, (xyxy, conf, cls, tracks, _), G in zip(
                frames, indices, results, parsed, Gs):
            # Only confident detections go into the JSON (tracking / calibration saw them all)
            show = conf >= DISPLAY_CONFIDENCE
            boxes = np.rint(xyxy[show]).astype(int).tolist()
            det = [[c, p, *b] for c, p, b in zip(cls[show].tolist(),
                                                 np.round(conf[show], 2).tolist(), boxes)]
            self._rows.append({
                "frame": int(index),
                "G": G,                                  # reference view -> this frame
                "det": det,
                "tracks": tracks,
            })

            if index in self._calib_frames:
                self._tried += 1
                dets = detections_from_result(result)    # tiny, done here; the heavy part is not
                self._calib_jobs.append(self._calib_pool.submit(self._calibrate, frame, dets, G))
        t3 = time.perf_counter()

        self.timings["track"] += t1 - t0
        self.timings["camera"] += t2 - t1
        self.timings["rows"] += t3 - t2

    # --- tracking -----------------------------------------------------------------------

    def _player_class_ids(self, names):
        if self._class_ids is None:
            wanted = {_norm(n) for n in cfg.PLAYER_CLASSES}
            ids = [int(i) for i, n in names.items() if _norm(n) in wanted]
            if not ids:
                raise RuntimeError(
                    f"vision.pt has no class matching PLAYER_CLASSES {list(cfg.PLAYER_CLASSES)}. "
                    f"Classes in the model: {sorted(names.values())}. "
                    f"Set PLAYER_CLASSES in utils/pose_config.py.")
            self._class_ids = ids
        return self._class_ids

    def _track(self, xyxy, conf, cls, names, frame):
        """Player boxes -> tracked boxes [x1, y1, x2, y2, id, conf] (pixels)."""
        ids = self._player_class_ids(names)             # also checks that the class exists
        keep = np.isin(cls, ids)
        if not keep.any():
            return np.empty((0, 6))
        tracks = self.tracker.update(_Detections(xyxy[keep], conf[keep], cls[keep]), frame)
        if tracks is None or len(tracks) == 0:
            return np.empty((0, 6))
        return np.asarray(tracks)[:, :6]

    # --- calibration (runs in a background thread, one frame per job) ---------------------

    def _calibrate(self, frame, dets, G):
        """Returns (had_anchors, (quality, reference-view H) or None, seconds spent)."""
        t0 = time.perf_counter()
        assigned, candidate = self._calibrate_core(frame, dets, G)
        return assigned, candidate, time.perf_counter() - t0

    @staticmethod
    def _calibrate_core(frame, dets, G):
        found = assign_anchors(dets)
        if not found:
            return False, None
        H0 = coarse_homography(found)
        if H0 is None:
            return True, None
        names = list(found)
        H, quality = refine_homography(frame, H0,
                                       [ANCHOR_WORLD[n] for n in names],
                                       [found[n] for n in names])
        if quality >= cfg.MIN_QUALITY and plausible(H, frame.shape):
            # Store in the reference view so frames from a moving camera can be combined
            H_ref = np.linalg.inv(G) @ H
            return True, (quality, H_ref / H_ref[2, 2])
        return True, None

    # --- after the pass ------------------------------------------------------------------

    def finish(self, truncated=False):
        """Collect the calibration, project the tracks to court metres, build the JSON."""
        t0 = time.perf_counter()
        try:
            for job in self._calib_jobs:
                assigned, candidate, seconds = job.result()
                self._assigned += int(assigned)
                self.timings["calib_cpu"] += seconds
                if candidate is not None:
                    self._candidates.append(candidate)
        finally:
            self._calib_jobs.clear()
            self.close()
        self.timings["calib_wait"] += time.perf_counter() - t0

        if not self._rows:
            raise RuntimeError("No frames were analysed.")
        if not self._candidates:
            raise CalibrationError(
                f"Could not locate the court reliably: {self._assigned} of {self._tried} sampled "
                f"frames had a usable set of court markings and none passed the line-alignment "
                f"check. Make sure the whole half court is visible. "
                f"Classes known to the model: {self.class_names}.")

        t0 = time.perf_counter()
        cal = combine(self._candidates, self._frame_shape, self._tried)
        smooth = _Smoother(self.fps)
        (x_lo, x_hi), (y_lo, y_hi) = cfg.PLAYER_X_RANGE, cfg.PLAYER_Y_RANGE

        frames = []
        for row in self._rows:
            # Court metres -> pixels of THIS frame, and its inverse
            H_t = row["G"] @ cal.H_world_to_img
            H_t = H_t / H_t[2, 2]
            H_inv = np.linalg.inv(H_t)

            tracks = row["tracks"]
            players = []
            if len(tracks):
                # Foot point = midpoint of the bottom edge of the box
                feet = np.stack([(tracks[:, 0] + tracks[:, 2]) / 2, tracks[:, 3]], axis=1)
                court_pts = cv2.perspectiveTransform(
                    np.float32(feet).reshape(1, -1, 2), H_inv)[0]
                for i, (cx, cy) in enumerate(court_pts):
                    if not (np.isfinite(cx) and np.isfinite(cy)):
                        continue
                    if not (x_lo <= cx <= x_hi and y_lo <= cy <= y_hi):
                        continue                                    # spectator, umpire, ...
                    track_id = int(tracks[i, 4])
                    x, y = smooth(track_id, float(cx), float(cy), row["frame"])
                    players.append({"id": track_id, "x": round(x, 3), "y": round(y, 3),
                                    "box": [round(float(v), 1) for v in tracks[i, :4]]})
            frames.append({"frame": row["frame"], "t": round(row["frame"] / self.fps, 3),
                           "H": H_t.ravel().tolist(),
                           "det": row["det"], "players": players})

        warnings = []
        if not cal.camera_static:
            warnings.append("Camera motion tracking may have drifted, so court lines and "
                            "positions may be less accurate in parts of the video.")
        if cal.quality < 0.7:
            warnings.append("The court lines matched only partly, so positions may be less accurate.")
        if truncated:
            warnings.append("Part of the video could not be read, so the result is shorter "
                            "than the original.")

        height, width = self._frame_shape[:2]
        result = {
            "fps": self.fps,
            "frame_size": [int(width), int(height)],        # pixels of the processed frames
            "analysis_interval_frames": self.frame_interval,
            "truncated": bool(truncated),
            "classes": self.class_names,
            "court": {"width": COURT_WIDTH, "half_length": HALF_LENGTH},
            "calibration": {**cal.info(), "h_court_to_img": cal.H_world_to_img.tolist()},
            "warnings": warnings,
            "summary": {"players": summarize(frames)},
            "frames": frames,
        }
        self.timings["project"] += time.perf_counter() - t0
        return result

    def report(self):
        """Text table of where the analyzer spent its time (printed when debug.profile is on)."""
        t = self.timings
        rows = (
            ("ByteTrack + parsing detections", "track", "post thread"),
            ("camera motion", "camera", "post thread"),
            ("row building + calibration hand-off", "rows", "post thread"),
            ("calibration compute, all jobs summed", "calib_cpu", "background threads"),
            ("finish(): waiting for calibration", "calib_wait", "after the pass"),
            ("finish(): combine + project + smooth", "project", "after the pass"),
        )
        lines = ["=== Analyzer time ==="]
        lines += [f"  {label:<40}{t[key]:7.2f}s  ({where})" for label, key, where in rows]
        lines.append("")
        return "\n".join(lines)


# --- Summary ------------------------------------------------------------------------------

def summarize(records):
    """Per-player distance, speed and time spent in the front / mid / rear third."""
    tracks = {}
    for record in records:
        for p in record["players"]:
            tracks.setdefault(p["id"], []).append((record["t"], p["x"], p["y"]))

    players = []
    for track_id, points in sorted(tracks.items()):
        if len(points) < cfg.MIN_TRACK_FRAMES:
            continue
        arr = np.array(points)                                       # t, x, y
        dt = np.diff(arr[:, 0])
        dist = np.hypot(np.diff(arr[:, 1]), np.diff(arr[:, 2]))
        ok = (dt > 0) & (dt <= 1.0)                                  # ignore gaps in the track
        speeds = dist[ok] / dt[ok]
        zones = [court_zone(y) for y in arr[:, 2]]
        players.append({
            "id": track_id,
            "samples": len(points),
            "first_seen_s": round(float(arr[0, 0]), 2),
            "last_seen_s": round(float(arr[-1, 0]), 2),
            "distance_m": round(float(dist[ok].sum()), 1),
            "avg_speed_mps": round(float(speeds.mean()), 2) if len(speeds) else 0.0,
            "peak_speed_mps": round(float(np.percentile(speeds, 95)), 2) if len(speeds) else 0.0,
            "zones": {z: round(zones.count(z) / len(zones), 3) for z in ("front", "mid", "rear")},
        })
    return players