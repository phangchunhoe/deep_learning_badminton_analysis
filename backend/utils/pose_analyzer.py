# utils/pose_analyzer.py
"""Player tracking on the court: pose model -> foot point -> court metres.

PoseAnalyzer plugs into utils.pipeline.run_pipeline in place of the default detection
analyzer. For every analysed frame it
    1. runs the pose model with a tracker (stable player IDs, 17 keypoints per player),
    2. takes the ankle midpoint as the foot point (the bottom of the box if no ankle is seen),
    3. converts it to court coordinates with the calibration,
    4. smooths each player's track and drops people who are not on the court,
    5. draws the skeletons, court lines, coordinates and a top-down mini court.
"""

import math
import threading
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from utils import pose_config as cfg
from utils.backend import run_device, use_half
from utils.court import (COURT_WIDTH, HALF_LENGTH, SEGMENTS, Calibration, court_zone)
from utils.frames import make_overlay_from_drawer

# COCO keypoint order: 0 nose, 5/6 shoulders, 7/8 elbows, 9/10 wrists, 11/12 hips,
# 13/14 knees, 15/16 ankles
LEFT_ANKLE, RIGHT_ANKLE = 15, 16
SKELETON = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12),
            (11, 13), (13, 15), (12, 14), (14, 16), (0, 1), (0, 2), (1, 3), (2, 4)]
PALETTE = [(60, 76, 231), (113, 204, 46), (219, 152, 52), (15, 196, 241),
           (182, 89, 155), (156, 188, 26), (34, 126, 230), (193, 182, 52)]
FONT = cv2.FONT_HERSHEY_SIMPLEX

# One pose model shared by all requests. YOLO trackers are not thread-safe, so a job holds
# pose_lock for its whole run (see pose_routes.py).
pose_lock = threading.Lock()
_pose_model = None


def _pick_device():
    if cfg.POSE_DEVICE != "auto":
        return cfg.POSE_DEVICE
    if Path(str(cfg.POSE_MODEL_PATH)).is_dir():      # exported OpenVINO folder
        return run_device
    return run_device if run_device.startswith("cuda") else "cpu"


def load_pose_model():
    global _pose_model
    if _pose_model is None:
        device = _pick_device()
        print(f"Pose model: {cfg.POSE_MODEL_PATH} on {device}")
        _pose_model = (YOLO(str(cfg.POSE_MODEL_PATH)), device)
    return _pose_model


def _pt(p):
    return int(round(float(p[0]))), int(round(float(p[1])))


class PoseAnalyzer:
    batch_size = 1          # the tracker needs the frames one at a time, in order

    def __init__(self, calibration: Calibration):
        self.cal = calibration
        self.model, self.device = load_pose_model()
        self.fps = 30.0
        self.frame_interval = 1
        self.records = []           # one entry per analysed frame, returned to the frontend
        self._first = True          # the first call resets the tracker
        self._state = {}            # track id -> smoothing state

        # The court lines never move (fixed camera), so project them once
        self._court_lines = []
        for x1, y1, x2, y2 in SEGMENTS:
            a, b = self.cal.to_image([(x1, y1), (x2, y2)])
            self._court_lines.append((_pt(np.clip(a, -50000, 50000)),
                                      _pt(np.clip(b, -50000, 50000))))

    # --- pipeline interface -------------------------------------------------------------

    def start(self, fps, frame_interval):
        self.fps = float(fps)
        self.frame_interval = int(frame_interval)

    def analyze(self, frames, indices):
        overlays = []
        for frame, index in zip(frames, indices):
            players = self._players(self._track(frame), index)
            self.records.append({
                "frame": int(index),
                "t": round(index / self.fps, 3),
                "players": [{"id": p["id"], "x": round(p["x"], 3), "y": round(p["y"], 3),
                             "src": p["src"]} for p in players],
            })
            height, width = frame.shape[:2]
            overlays.append(make_overlay_from_drawer(
                lambda img, players=players: self._draw(img, players), height, width))
        return overlays

    # --- tracking -----------------------------------------------------------------------

    def _track(self, frame):
        kwargs = dict(persist=not self._first, tracker=cfg.TRACKER, conf=cfg.POSE_CONFIDENCE,
                      imgsz=cfg.POSE_IMG_SIZE, device=self.device, verbose=False)
        if self.device.startswith("cuda") and use_half:
            kwargs["half"] = True
        result = self.model.track(frame, **kwargs)[0]
        self._first = False
        return result

    @staticmethod
    def _foot_point(box, kxy, kcf):
        ankles = [kxy[i] for i in (LEFT_ANKLE, RIGHT_ANKLE) if kcf[i] >= cfg.KEYPOINT_CONFIDENCE]
        if ankles:
            return np.mean(ankles, axis=0), "ankles"
        return np.array([(box[0] + box[2]) / 2, box[3]]), "bbox"

    def _smooth(self, track_id, x, y, index):
        """Light smoothing per player, and a guard against impossible jumps."""
        if track_id is None:
            return x, y
        state = self._state.get(track_id)
        if state is None:
            self._state[track_id] = {"x": x, "y": y, "index": index, "bad": 0}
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

    def _players(self, result, index):
        boxes = result.boxes
        if boxes is None or len(boxes) == 0 or result.keypoints is None:
            return []

        xyxy = boxes.xyxy.cpu().numpy()
        ids = boxes.id.int().cpu().tolist() if boxes.id is not None else [None] * len(xyxy)
        kxy = result.keypoints.xy.cpu().numpy()                     # (N, 17, 2)
        kcf = (result.keypoints.conf.cpu().numpy() if result.keypoints.conf is not None
               else np.ones(kxy.shape[:2]))

        feet, sources = zip(*(self._foot_point(xyxy[i], kxy[i], kcf[i]) for i in range(len(xyxy))))
        court = self.cal.to_court(feet)

        (x_lo, x_hi), (y_lo, y_hi) = cfg.PLAYER_X_RANGE, cfg.PLAYER_Y_RANGE
        players = []
        for i, (cx, cy) in enumerate(court):
            if not (np.isfinite(cx) and np.isfinite(cy)):
                continue
            if not (x_lo <= cx <= x_hi and y_lo <= cy <= y_hi):
                continue                                            # spectator, umpire, ...
            x, y = self._smooth(ids[i], float(cx), float(cy), index)
            players.append({"id": ids[i], "x": x, "y": y, "src": sources[i], "foot": feet[i],
                            "box": xyxy[i], "kxy": kxy[i], "kcf": kcf[i]})
        return players

    # --- drawing ------------------------------------------------------------------------

    def _draw(self, img, players):
        for a, b in self._court_lines:
            cv2.line(img, a, b, (255, 220, 0), 1, cv2.LINE_AA)
        for p in players:
            self._draw_player(img, p)
        if cfg.MINIMAP_IN_VIDEO:
            self._draw_minimap(img, players)
        return img

    @staticmethod
    def _colour(player):
        return PALETTE[(player["id"] or 0) % len(PALETTE)]

    def _draw_player(self, img, p):
        colour = self._colour(p)
        kxy, kcf = p["kxy"], p["kcf"]
        for a, b in SKELETON:
            if kcf[a] > 0.3 and kcf[b] > 0.3:
                cv2.line(img, _pt(kxy[a]), _pt(kxy[b]), colour, 2, cv2.LINE_AA)
        cv2.circle(img, _pt(p["foot"]), 6, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(img, _pt(p["foot"]), 4, (0, 255, 255), -1, cv2.LINE_AA)
        label = f"P{p['id'] if p['id'] is not None else '?'}  {p['x']:.2f}, {p['y']:.2f} m"
        x1, y1 = _pt(p["box"][:2])
        cv2.putText(img, label, (x1, max(14, y1 - 6)), FONT, 0.55, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, label, (x1, max(14, y1 - 6)), FONT, 0.55, colour, 2, cv2.LINE_AA)

    def _draw_minimap(self, img, players):
        """Top-down half court in the bottom-right corner: net at the top, players as dots."""
        width, height = self.cal.image_size
        pad = 0.5
        map_w = int(width * cfg.MINIMAP_WIDTH_FRAC)
        scale = map_w / (COURT_WIDTH + 2 * pad)
        map_h = int((HALF_LENGTH + 2 * pad) * scale)
        ox = 12 if "left" in cfg.MINIMAP_CORNER else width - map_w - 12
        oy = 12 if "top" in cfg.MINIMAP_CORNER else height - map_h - 12
        if ox < 0 or oy < 0:
            return

        def to_px(x, y):
            return int(ox + (x + pad) * scale), int(oy + (y + pad) * scale)

        cv2.rectangle(img, (ox, oy), (ox + map_w, oy + map_h), (40, 90, 40), -1)
        for x1, y1, x2, y2 in SEGMENTS:
            cv2.line(img, to_px(x1, y1), to_px(x2, y2), (255, 255, 255), 1, cv2.LINE_AA)
        cv2.line(img, to_px(-0.2, 0), to_px(COURT_WIDTH + 0.2, 0), (190, 190, 190), 3)   # the net
        for p in players:
            x = min(max(p["x"], -pad), COURT_WIDTH + pad)
            y = min(max(p["y"], -pad), HALF_LENGTH + pad)
            cv2.circle(img, to_px(x, y), 6, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(img, to_px(x, y), 4, self._colour(p), -1, cv2.LINE_AA)


# --- Summary ------------------------------------------------------------------------------

def summarize(records):
    """Per-player distance, speed and time spent in the front / mid / rear third."""
    tracks = {}
    for record in records:
        for p in record["players"]:
            if p["id"] is not None:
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