# utils/analysis.py
"""Everything the video needs, computed in ONE pass over the video.

While the frames go through vision.pt (see utils/inference.py), the Analyzer
    1. keeps the detections of every analysed frame (boxes, classes, confidences; only those
       above DISPLAY_CONFIDENCE go into the JSON),
    2. keeps the raw player boxes of every analysed frame, with a colour histogram of each
       player's shirt (no tracking yet: tracking happens in court metres, in finish(), once the
       court is calibrated),
    3. follows the camera motion between analysed frames: a similarity fit (shift, scale,
       rotation) to optical flow on the background, computed at half resolution, the frames of
       one batch in parallel. A step that is not trustworthy counts as "no motion",
    4. calibrates the court on ~CALIB_FRAMES evenly spaced frames, using the detections that
       are already there (no extra inference, no extra video reading), in BACKGROUND THREADS
       so the pass never waits for it. Each frame labels the court markings by rules first and
       by a line-checked search when the rules fail or fit badly (utils/court.py). Every good
       calibration is stored as a KEYFRAME: the measured court->image matrix of that frame
       plus the camera-motion matrix the chain had for it.
When the pass is over, finish()
    * decides whether the camera was fixed (then the camera chain is replaced by the identity),
    * throws out calibrations that disagree with the median one, and combines the rest into one
      reference calibration,
    * turns the keyframes into corner corrections (how far each measured court corner is from
      where the camera chain predicts it), median-filters them over neighbouring keyframes,
      drops disagreeing keyframes and interpolates the rest between the keyframes,
    * builds the court of every frame from its four projected corners, smoothed over time,
    * projects the player foot points (midpoint of the bottom edge of the box) to court metres,
      drops what is off court, tracks the players in metres (utils/court_tracker.py) using
      positions from the camera chain only (so the keyframe correction cannot move the IDs),
      smooths the tracks, and returns one JSON-ready dict.
The frontend draws everything from that dict, and the export endpoint (utils/render.py) draws
the same data onto the video.
"""

import math
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter

from config import CALIBRATION_THREADS, CAMERA_THREADS, DISPLAY_CONFIDENCE
from utils import pose_config as cfg
from utils.backend import batch_size, predict_frames
from utils.court import (ANCHOR_WORLD, COURT_WIDTH, HALF_LENGTH, CalibrationError, _norm,
                         choose_assignment, combine, court_zone, detections_from_result,
                         line_mask, plausible, refine_homography, sample_model_points)
from utils.court_tracker import CourtTracker

# One analysis at a time: the GPU is shared and the analyzer keeps state between frames.
analysis_lock = threading.Lock()

# Camera motion is estimated on frames shrunk by this factor (court calibration still refines
# against the full-resolution lines). _S maps full-resolution pixels to the shrunk ones.
CAMERA_SCALE = 0.5
_S = np.diag([CAMERA_SCALE, CAMERA_SCALE, 1.0])
_S_INV = np.linalg.inv(_S)

# The four court corners (metres), in the order getPerspectiveTransform gets them
_CORNERS_WORLD = np.float32([[0, 0], [COURT_WIDTH, 0], [COURT_WIDTH, HALF_LENGTH], [0, HALF_LENGTH]])


class _Keyframe(NamedTuple):
    """One good court calibration of one analysed frame."""
    frame: int              # frame number within the video
    quality: float          # fraction of model-line points that sit on painted lines
    markings: int           # how many court markings the calibration was built from
    G: np.ndarray           # camera-motion chain, reference view -> this frame
    H_meas: np.ndarray      # MEASURED court -> this frame (refined against the lines)
    H_ref: np.ndarray       # the same measurement moved into the reference view (inv(G) @ H_meas)


def _arrays(result):
    """(xyxy, conf, cls) of one vision.pt result as numpy arrays (possibly empty).
    ONE GPU->CPU transfer: boxes.data is [x1, y1, x2, y2, conf, cls] per row."""
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return np.empty((0, 4)), np.empty(0), np.empty(0, int)
    d = boxes.data.cpu().numpy().astype(float)
    return d[:, :4], d[:, 4], d[:, 5].astype(int)


def _persp(H, points):
    """Apply a 3x3 matrix to (N, 2) points."""
    return cv2.perspectiveTransform(np.float32(points).reshape(1, -1, 2), np.asarray(H))[0].astype(float)


def _shirt_features(frame, person):
    """Colour histogram of the shirt area of every player box ([x1, y1, x2, y2, conf] rows).
    Hue / saturation / brightness, L1-normalised. Grey pixels (white, black, grey shirts) have
    no meaningful hue, so their hue is zeroed and only brightness tells them apart.
    A box that is too small or outside the frame gets an all-zero row: 'appearance unknown'."""
    bins = list(cfg.APPEARANCE_BINS)
    out = np.zeros((len(person), int(np.prod(bins))), np.float32)
    if not len(person):
        return out
    frame_h, frame_w = frame.shape[:2]
    (top, bottom), (left, right) = cfg.SHIRT_Y, cfg.SHIRT_X
    for i, (bx1, by1, bx2, by2, _) in enumerate(person):
        bw, bh = bx2 - bx1, by2 - by1
        if bw < 4 or bh < 8:
            continue
        xa, xb = int(max(0, bx1 + left * bw)), int(min(frame_w, bx1 + right * bw))
        ya, yb = int(max(0, by1 + top * bh)), int(min(frame_h, by1 + bottom * bh))
        if xb - xa < 2 or yb - ya < 2:
            continue
        hsv = cv2.cvtColor(frame[ya:yb, xa:xb], cv2.COLOR_BGR2HSV)
        hsv[..., 0][hsv[..., 1] < 40] = 0
        hist = cv2.calcHist([hsv], [0, 1, 2], None, bins, [0, 180, 0, 256, 0, 256]).ravel()
        total = float(hist.sum())
        if total > 0:
            out[i] = hist / total
    return out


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


# --- Court of every frame -----------------------------------------------------------------

def _corner_deltas(keys, H_cal):
    """For every keyframe: where the court corners were MEASURED minus where the camera chain
    predicts them (G @ H_cal). Shape (K, 8): the 4 corners x (dx, dy), in pixels."""
    out = []
    for k in keys:
        out.append((_persp(k.H_meas, _CORNERS_WORLD) - _persp(k.G @ H_cal, _CORNERS_WORLD)).ravel())
    return np.stack(out)


def _agree(deltas):
    """Median-filter the keyframe corrections over DRIFT_MEDIAN_WINDOW neighbours.
    Returns (filtered, deviation): the filtered corrections and, per keyframe, how far its own
    correction is from the filtered one (px, worst corner)."""
    filtered = median_filter(deltas, size=(cfg.DRIFT_MEDIAN_WINDOW, 1), mode="nearest")
    deviation = np.linalg.norm((deltas - filtered).reshape(len(deltas), 4, 2), axis=2).max(axis=1)
    return filtered, deviation


def _drift_corners(drift_keys, H_cal):
    """Keyframe corner corrections that agree with each other, ready to interpolate.
    Returns (frame numbers, corrections (K, 8), number of keyframes dropped)."""
    deltas = _corner_deltas(drift_keys, H_cal)
    dropped = 0
    if len(drift_keys) >= 3:
        _, deviation = _agree(deltas)
        good = deviation <= cfg.DRIFT_OUTLIER_PX
        dropped = int((~good).sum())
        drift_keys = [k for k, g in zip(drift_keys, good) if g]
        deltas = deltas[good]
    if len(drift_keys) >= 2:
        deltas, _ = _agree(deltas)
    return np.array([k.frame for k in drift_keys], float), deltas, dropped


def _smooth_corners(corners):
    """corners: (N, 4, 2), one row per analysed frame. Short median, then Gaussian."""
    if len(corners) < 3:
        return corners
    if cfg.H_SMOOTH_MEDIAN > 1:
        corners = median_filter(corners, size=(cfg.H_SMOOTH_MEDIAN, 1, 1), mode="nearest")
    if cfg.H_SMOOTH_SIGMA > 0:
        corners = gaussian_filter1d(corners, cfg.H_SMOOTH_SIGMA, axis=0, mode="nearest")
    return corners


def _project_players(person, H_out_inv, H_track_inv):
    """Raw player boxes [x1, y1, x2, y2, conf] -> (indices of the boxes on court, their foot
    points in court metres from the OUTPUT matrix, the same from the TRACKING matrix).
    Drops everything off court (spectators, umpire, the other side of the net) and boxes that
    sit on top of a more confident box (the same person detected twice)."""
    if not len(person):
        return np.empty(0, int), np.empty((0, 2)), np.empty((0, 2))

    # Foot point = midpoint of the bottom edge of the box
    feet = np.stack([(person[:, 0] + person[:, 2]) / 2, person[:, 3]], axis=1)
    out = _persp(H_out_inv, feet)
    track = _persp(H_track_inv, feet)

    (x_lo, x_hi), (y_lo, y_hi) = cfg.PLAYER_X_RANGE, cfg.PLAYER_Y_RANGE
    on_court = (np.isfinite(out).all(axis=1) & np.isfinite(track).all(axis=1)
                & (out[:, 0] >= x_lo) & (out[:, 0] <= x_hi)
                & (out[:, 1] >= y_lo) & (out[:, 1] <= y_hi))
    idx = np.flatnonzero(on_court)

    keep = []
    for i in idx[np.argsort(-person[idx, 4])]:
        if all(np.hypot(*(out[i] - out[j])) >= cfg.TRACK_DEDUP_M for j in keep):
            keep.append(int(i))
    keep.sort()
    keep = np.array(keep, int)
    return keep, out[keep], track[keep]


class Analyzer:
    """Plugs into utils.inference.run_inference (batch_size, start, detect, process)."""

    def __init__(self, total_frames):
        self.batch_size = batch_size            # vision.pt detects several frames per call on NVIDIA
        self.total_frames = total_frames
        self.fps = 30.0
        self.frame_interval = 1
        self.class_names = []

        self._class_ids = None                  # class ids of the players (found on first use)
        self._frame_shape = None                # shape of the processed (downscaled) frames
        self._rows = []                         # one per analysed frame, still in pixel space
        self._calib_frames = set()              # frame numbers used for the court calibration
        self._calib_jobs = []                   # futures of the background calibrations
        self._keyframes = []                    # one _Keyframe per good calibration frame
        self._methods = Counter()               # how the markings were labelled: "rules" / "search"
        self._tried = 0
        self._assigned = 0
        self._steps_ignored = 0                 # camera-motion steps that were not trustworthy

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
        between FULL-resolution pixels, or None if it could not be estimated or not trusted
        (None means "the camera did not move": the chain simply keeps its last matrix).

        A similarity fit (shift, scale, rotation: 4 parameters) instead of a full homography:
        the tracked points are mostly court lines in a narrow band, which cannot pin down the
        perspective terms of a homography, so those would wander. The keyframes correct what a
        similarity cannot express.
        Players are masked out, so only the background (court lines, floor, walls) counts."""
        prev, cur, player_xyxy = args
        mask = np.full(prev.shape, 255, np.uint8)
        for x1, y1, x2, y2 in (player_xyxy * CAMERA_SCALE).astype(int):
            cv2.rectangle(mask, (x1, y1), (x2, y2), 0, -1)
        p0 = cv2.goodFeaturesToTrack(prev, 300, 0.01, 6, mask=mask)
        if p0 is None or len(p0) < cfg.CAMERA_MIN_INLIERS:
            return None
        p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, cur, p0, None)
        ok = st.ravel() == 1
        if ok.sum() < cfg.CAMERA_MIN_INLIERS:
            return None
        M, inliers = cv2.estimateAffinePartial2D(
            p0[ok], p1[ok], method=cv2.RANSAC, ransacReprojThreshold=1.5)   # 1.5 px here = 3 px full-res
        if M is None or inliers is None:
            return None
        n_in = int(inliers.sum())
        if n_in < cfg.CAMERA_MIN_INLIERS or n_in < cfg.CAMERA_MIN_INLIER_RATIO * int(ok.sum()):
            return None                                   # too few points agree: not trustworthy

        h, w = prev.shape[:2]
        corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        moved = cv2.transform(corners[None], M)[0]
        if np.linalg.norm(moved - corners, axis=1).max() > cfg.CAMERA_MAX_STEP_FRAC * w:
            return None                                   # a jump no real camera makes in one step

        Gs = np.vstack([M, [0.0, 0.0, 1.0]])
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
                else:
                    self._steps_ignored += 1
            out.append(self._G.copy())
        self._prev_small = smalls[-1]
        return out

    # --- inference pass interface --------------------------------------------------------

    def start(self, fps, frame_interval):
        self.fps = float(fps)
        self.frame_interval = int(frame_interval)

        # Calibrate on evenly spaced analysed frames
        analysed = max(1, -(-self.total_frames // self.frame_interval))
        picks = np.linspace(0.02, 0.98, cfg.CALIB_FRAMES) * (analysed - 1)
        self._calib_frames = {int(round(p)) * self.frame_interval for p in picks}

    def detect(self, frames):
        return predict_frames(frames)           # ONE batched vision.pt call (GPU)

    def process(self, frames, indices, results):
        """CPU stage for one batch. The camera motion of the batch runs in parallel,
        calibration is handed to background threads. Players are only collected here (with
        their shirt colours): they are tracked in court metres in finish()."""
        t0 = time.perf_counter()
        parsed = []
        for frame, result in zip(frames, results):
            if self._frame_shape is None:
                self._frame_shape = frame.shape
                names = result.names
                self.class_names = ([str(names.get(i, i)) for i in range(max(names) + 1)]
                                    if names else [])

            xyxy, conf, cls = _arrays(result)
            is_player = np.isin(cls, self._player_class_ids(result.names))
            players = xyxy[is_player]                       # every player box: masks the background
            seen = is_player & (conf >= cfg.PLAYER_MIN_CONF)
            person = (np.column_stack([xyxy[seen], conf[seen]])    # [x1, y1, x2, y2, conf]
                      if seen.any() else np.empty((0, 5)))
            feat = _shirt_features(frame, person)
            parsed.append((xyxy, conf, cls, person, feat, players))
        t1 = time.perf_counter()

        Gs = self._camera_batch(frames, [p[5] for p in parsed])
        t2 = time.perf_counter()

        for frame, index, result, (xyxy, conf, cls, person, feat, _), G in zip(
                frames, indices, results, parsed, Gs):
            # Only confident detections go into the JSON (calibration saw them all)
            show = conf >= DISPLAY_CONFIDENCE
            boxes = np.rint(xyxy[show]).astype(int).tolist()
            det = [[c, p, *b] for c, p, b in zip(cls[show].tolist(),
                                                 np.round(conf[show], 2).tolist(), boxes)]
            self._rows.append({
                "frame": int(index),
                "G": G,                                  # reference view -> this frame
                "det": det,
                "person": person,                        # raw player boxes, pixel space
                "feat": feat,                            # their shirt colour histograms
            })

            if index in self._calib_frames:
                self._tried += 1
                dets = detections_from_result(result)    # tiny, done here; the heavy part is not
                self._calib_jobs.append(
                    self._calib_pool.submit(self._calibrate, frame, dets, G, int(index)))
        t3 = time.perf_counter()

        self.timings["parse"] += t1 - t0
        self.timings["camera"] += t2 - t1
        self.timings["rows"] += t3 - t2

    # --- players ------------------------------------------------------------------------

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

    # --- calibration (runs in a background thread, one frame per job) ---------------------

    def _calibrate(self, frame, dets, G, index):
        """Returns (had_a_labelling, _Keyframe or None, labelling method, seconds spent)."""
        t0 = time.perf_counter()
        assigned, keyframe, method = self._calibrate_core(frame, dets, G, index)
        return assigned, keyframe, method, time.perf_counter() - t0

    @staticmethod
    def _calibrate_core(frame, dets, G, index):
        mask = line_mask(frame)                          # used by the labelling AND the refinement
        chosen = choose_assignment(frame, dets, mask)    # rules first, line-checked search as fallback
        if chosen is None:
            return False, None, None
        _, found, H0, method = chosen
        names = list(found)
        H, quality = refine_homography(frame, H0,
                                       [ANCHOR_WORLD[n] for n in names],
                                       [found[n] for n in names], mask)
        if quality >= cfg.MIN_QUALITY and plausible(H, frame.shape):
            # Also stored in the reference view so frames from a moving camera can be combined
            H_ref = np.linalg.inv(G) @ H
            return True, _Keyframe(index, quality, len(found), G, H, H_ref / H_ref[2, 2]), method
        return True, None, method

    # --- after the pass ------------------------------------------------------------------

    def _camera_motion_px(self):
        """Largest distance (px) any frame corner was moved by the camera chain."""
        h, w = self._frame_shape[:2]
        corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        return max(float(np.linalg.norm(_persp(row["G"], corners) - corners, axis=1).max())
                   for row in self._rows)

    def finish(self, truncated=False):
        """Collect the calibration, build the court of every frame, project the players to
        court metres, track them there, build the JSON."""
        t0 = time.perf_counter()
        try:
            for job in self._calib_jobs:
                assigned, keyframe, method, seconds = job.result()
                self._assigned += int(assigned)
                self.timings["calib_cpu"] += seconds
                if method:
                    self._methods[method] += 1
                if keyframe is not None:
                    self._keyframes.append(keyframe)
        finally:
            self._calib_jobs.clear()
            self.close()
        self.timings["calib_wait"] += time.perf_counter() - t0

        if not self._rows:
            raise RuntimeError("No frames were analysed.")
        if not self._keyframes:
            raise CalibrationError(
                f"Could not locate the court reliably: {self._assigned} of {self._tried} sampled "
                f"frames had a usable set of court markings and none passed the line-alignment "
                f"check. Make sure the whole half court is visible. "
                f"Classes known to the model: {self.class_names}.")

        t0 = time.perf_counter()
        keys = sorted(self._keyframes, key=lambda k: k.frame)

        # 1. Fixed camera? Then the chain is only noise: replace it by the identity
        camera_motion = self._camera_motion_px()
        camera_fixed = camera_motion < cfg.CAMERA_STATIC_PX
        if camera_fixed:
            eye = np.eye(3)
            for row in self._rows:
                row["G"] = eye
            keys = [k._replace(G=eye, H_ref=k.H_meas / k.H_meas[2, 2]) for k in keys]

        # 2. Consensus: a calibration whose lines sit far from the median calibration is wrong
        model = sample_model_points(step=0.2, min_y=0.0)
        in_ref = np.stack([_persp(k.H_ref, model) for k in keys])
        spread = np.linalg.norm(in_ref - np.median(in_ref, axis=0), axis=2).mean(axis=1)
        tolerance = cfg.CONSENSUS_TOL_STATIC_PX if camera_fixed else cfg.CONSENSUS_TOL_MOVING_PX
        agree = spread <= tolerance
        if not agree.any():
            agree[:] = True                                  # nothing agrees: better than nothing
        rejected = int((~agree).sum())
        keys = [k for k, a in zip(keys, agree) if a]

        cal = combine([(k.quality, k.H_ref) for k in keys], self._frame_shape, self._tried)
        H_cal = cal.H_world_to_img

        # 3. Keyframes that can correct the camera chain: good fit, enough markings, and they
        #    agree with their neighbours
        drift_keys = [k for k in keys if k.quality >= cfg.KEYFRAME_MIN_QUALITY
                      and k.markings >= cfg.DRIFT_MIN_MARKINGS]
        drift_frames, drift_deltas, drift_dropped = (
            _drift_corners(drift_keys, H_cal) if cfg.DRIFT_CORRECTION and len(drift_keys) >= 2
            else (np.empty(0), np.empty((0, 8)), 0))
        drift_on = len(drift_frames) >= 2

        # 4. The court of every frame, from its four projected corners
        #    chain only: where the camera chain puts the court (used for TRACKING)
        #    output: chain + keyframe correction, then smoothed over time (used for the JSON)
        numbers = np.array([r["frame"] for r in self._rows], float)
        chain_H = [row["G"] @ H_cal for row in self._rows]
        chain_corners = np.stack([_persp(H, _CORNERS_WORLD) for H in chain_H])        # (N, 4, 2)
        corners = chain_corners
        if drift_on:
            shift = np.stack([np.interp(numbers, drift_frames, drift_deltas[:, j])
                              for j in range(8)], axis=1).reshape(-1, 4, 2)
            corners = chain_corners + shift
        corners = _smooth_corners(corners)
        max_court_step = (float(np.linalg.norm(np.diff(corners, axis=0), axis=2).max())
                          if len(corners) > 1 else 0.0)

        tracker = CourtTracker(max_age_s=cfg.TRACK_MAX_AGE_S, max_speed=cfg.TRACK_MAX_SPEED_MPS,
                            gate_m=cfg.TRACK_GATE_M, max_ids=cfg.MAX_PLAYERS,
                            predict_s=cfg.TRACK_PREDICT_S,
                            app_weight=cfg.TRACK_APPEARANCE_WEIGHT,
                            app_alpha=cfg.TRACK_APPEARANCE_ALPHA,
                            app_update_max=cfg.TRACK_APPEARANCE_UPDATE_MAX,
                            shift_consistency_m=cfg.TRACK_SHIFT_CONSISTENCY_M,
                            reclaim_gate_m=cfg.TRACK_RECLAIM_GATE_M,
                            max_inherit_m=cfg.TRACK_MAX_INHERIT_M,
                            inherit_growth_mps=cfg.TRACK_INHERIT_GROWTH_MPS,
                            app_reject=cfg.TRACK_APP_REJECT)
        smooth = _Smoother(self.fps)

        frames = []
        for i, row in enumerate(self._rows):
            H_t = cv2.getPerspectiveTransform(_CORNERS_WORLD, np.float32(corners[i]))
            H_t = H_t.astype(float) / H_t[2, 2]
            H_out_inv = np.linalg.inv(H_t)
            H_track_inv = np.linalg.inv(chain_H[i] / chain_H[i][2, 2])

            person = row["person"]
            keep, pts_out, pts_track = _project_players(person, H_out_inv, H_track_inv)
            ids = tracker.update(row["frame"] / self.fps, pts_track,
                                 person[keep, 4] if len(keep) else None,
                                 row["feat"][keep] if len(keep) else None)

            players = []
            for k, track_id in enumerate(ids):
                if track_id is None:                    # more people than MAX_PLAYERS: dropped
                    continue
                x, y = smooth(track_id, float(pts_out[k, 0]), float(pts_out[k, 1]), row["frame"])
                players.append({"id": int(track_id), "x": round(x, 3), "y": round(y, 3),
                                "box": [round(float(v), 1) for v in person[keep[k], :4]]})
            frames.append({"frame": row["frame"], "t": round(row["frame"] / self.fps, 3),
                           "H": H_t.ravel().tolist(),
                           "det": row["det"], "players": players})

        warnings = []
        if not camera_fixed and not cal.camera_static and not drift_on:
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
            "calibration": {**cal.info(), "h_court_to_img": H_cal.tolist(),
                            "drift_corrected": drift_on,
                            "keyframes": len(drift_frames) if drift_on else 0,
                            "camera_fixed": bool(camera_fixed)},
            # Numbers for finding out why a court or an ID jumped (see the printed line)
            "diagnostics": {"camera_motion_px": round(camera_motion, 1),
                            "camera_steps_ignored": self._steps_ignored,
                            "calibrations_rejected": rejected,
                            "keyframes_dropped": drift_dropped,
                            "labelling": dict(self._methods),
                            "max_court_step_px": round(max_court_step, 2),
                            "tracker_global_shifts": tracker.shifts,
                            "tracker_events": tracker.events},
            "warnings": warnings,
            "summary": {"players": summarize(frames)},
            "frames": frames,
        }
        print(f"Diagnostics: camera moved {camera_motion:.1f}px (fixed={camera_fixed}), "
              f"{self._steps_ignored} camera steps ignored | labelling {dict(self._methods)} | "
              f"{rejected} calibrations rejected by consensus, {drift_dropped} keyframes dropped "
              f"| biggest court change between frames {max_court_step:.1f}px | "
              f"{tracker.shifts} tracker shifts")
        self.timings["project"] += time.perf_counter() - t0
        return result

    def report(self):
        """Text table of where the analyzer spent its time (printed when debug.profile is on)."""
        t = self.timings
        rows = (
            ("parsing detections + shirt colours", "parse", "post thread"),
            ("camera motion", "camera", "post thread"),
            ("row building + calibration hand-off", "rows", "post thread"),
            ("calibration compute, all jobs summed", "calib_cpu", "background threads"),
            ("finish(): waiting for calibration", "calib_wait", "after the pass"),
            ("finish(): combine + courts + project + track", "project", "after the pass"),
        )
        lines = ["=== Analyzer time ==="]
        lines += [f"  {label:<46}{t[key]:7.2f}s  ({where})" for label, key, where in rows]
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