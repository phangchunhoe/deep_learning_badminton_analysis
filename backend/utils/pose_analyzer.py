# utils/pose_analyzer.py
"""Player tracking on the court: vision.pt boxes -> foot point -> court metres.

PoseAnalyzer plugs into utils.pipeline.run_pipeline in place of the default detection
analyzer. No second model is used: the player boxes come from vision.pt, the same model
(and the same batching) as /analyze. For every analysed frame it
    1. runs vision.pt and keeps the boxes of the player class (cfg.PLAYER_CLASSES),
    2. tracks them with ByteTrack, so each player keeps a stable ID,
    3. takes the midpoint of the bottom edge of each box as the foot point,
    4. converts it to court coordinates with the calibration,
    5. smooths each player's track and drops people who are not on the court,
    6. draws the boxes, court lines and coordinates (and optionally a top-down mini court).
"""

import math
import threading

import cv2
import numpy as np
from ultralytics.trackers import BYTETracker
from ultralytics.utils import IterableSimpleNamespace

from utils import pose_config as cfg
from utils.backend import batch_size, predict_frames
from utils.court import COURT_WIDTH, HALF_LENGTH, SEGMENTS, Calibration, court_zone, _norm
from utils.frames import make_overlay_from_drawer

PALETTE = [(60, 76, 231), (113, 204, 46), (219, 152, 52), (15, 196, 241),
           (182, 89, 155), (156, 188, 26), (34, 126, 230), (193, 182, 52)]
FONT = cv2.FONT_HERSHEY_SIMPLEX

# A job holds this lock for its whole run (see pose_routes.py): one pose job at a time.
pose_lock = threading.Lock()


def _pt(p):
    return int(round(float(p[0]))), int(round(float(p[1])))


class _Detections:
    """The three things BYTETracker.update() reads from detections: conf, xywh and cls."""

    def __init__(self, xyxy, conf, cls):
        self.conf = conf
        self.cls = cls
        self.xywh = np.stack([(xyxy[:, 0] + xyxy[:, 2]) / 2, (xyxy[:, 1] + xyxy[:, 3]) / 2,
                              xyxy[:, 2] - xyxy[:, 0], xyxy[:, 3] - xyxy[:, 1]], axis=1)

    def __len__(self):
        return len(self.conf)


def _make_tracker(frame_rate):
    args = IterableSimpleNamespace(
        tracker_type="bytetrack",
        track_high_thresh=cfg.TRACK_HIGH_THRESH,
        track_low_thresh=cfg.TRACK_LOW_THRESH,
        new_track_thresh=cfg.NEW_TRACK_THRESH,
        track_buffer=cfg.TRACK_BUFFER,
        match_thresh=cfg.MATCH_THRESH,
        fuse_score=True,
    )
    return BYTETracker(args, frame_rate=max(1, int(round(frame_rate))))


class PoseAnalyzer:

    def __init__(self, calibration: Calibration):
        self.cal = calibration
        self.batch_size = batch_size    # vision.pt can detect several frames per call on NVIDIA
        self.fps = 30.0
        self.frame_interval = 1
        self.records = []               # one entry per analysed frame, returned to the frontend
        self._state = {}                # track id -> smoothing state
        self._class_ids = None          # class ids of the players in vision.pt (found on first use)
        self.tracker = _make_tracker(30)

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
        # The tracker only sees the analysed frames, so give it that rate
        self.tracker = _make_tracker(self.fps / self.frame_interval)

    def analyze(self, frames, indices):
        # One batched vision.pt call, then the tracker goes through the results in order
        results = predict_frames(frames)
        overlays = []
        for frame, index, result in zip(frames, indices, results):
            players = self._players(self._track(result, frame), index)
            self.records.append({
                "frame": int(index),
                "t": round(index / self.fps, 3),
                "players": [{"id": p["id"], "x": round(p["x"], 3), "y": round(p["y"], 3)}
                            for p in players],
            })
            height, width = frame.shape[:2]
            overlays.append(make_overlay_from_drawer(
                lambda img, players=players: self._draw(img, players), height, width))
        return overlays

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

    def _track(self, result, frame):
        """Player boxes of one vision.pt result -> tracked boxes [x1, y1, x2, y2, id, conf]."""
        boxes = result.boxes
        ids = self._player_class_ids(result.names)      # also checks the class exists
        if boxes is None or len(boxes) == 0:
            return np.empty((0, 6))

        cls = boxes.cls.cpu().numpy().astype(int)
        keep = np.isin(cls, ids)
        if not keep.any():
            return np.empty((0, 6))

        dets = _Detections(boxes.xyxy.cpu().numpy()[keep].astype(float),
                           boxes.conf.cpu().numpy()[keep].astype(float),
                           cls[keep])
        tracks = self.tracker.update(dets, frame)
        if tracks is None or len(tracks) == 0:
            return np.empty((0, 6))
        return np.asarray(tracks)[:, [0, 1, 2, 3, 4, 5]]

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

    def _players(self, tracks, index):
        if len(tracks) == 0:
            return []

        # Foot point = midpoint of the bottom edge of the box
        feet = np.stack([(tracks[:, 0] + tracks[:, 2]) / 2, tracks[:, 3]], axis=1)
        court = self.cal.to_court(feet)

        (x_lo, x_hi), (y_lo, y_hi) = cfg.PLAYER_X_RANGE, cfg.PLAYER_Y_RANGE
        players = []
        for i, (cx, cy) in enumerate(court):
            if not (np.isfinite(cx) and np.isfinite(cy)):
                continue
            if not (x_lo <= cx <= x_hi and y_lo <= cy <= y_hi):
                continue                                            # spectator, umpire, ...
            track_id = int(tracks[i, 4])
            x, y = self._smooth(track_id, float(cx), float(cy), index)
            players.append({"id": track_id, "x": x, "y": y,
                            "foot": feet[i], "box": tracks[i, :4]})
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
        x1, y1, x2, y2 = p["box"]
        cv2.rectangle(img, _pt((x1, y1)), _pt((x2, y2)), colour, 2, cv2.LINE_AA)
        cv2.circle(img, _pt(p["foot"]), 6, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(img, _pt(p["foot"]), 4, (0, 255, 255), -1, cv2.LINE_AA)
        label = f"P{p['id']}  {p['x']:.2f}, {p['y']:.2f} m"
        lx, ly = _pt((x1, y1))
        cv2.putText(img, label, (lx, max(14, ly - 6)), FONT, 0.55, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, label, (lx, max(14, ly - 6)), FONT, 0.55, colour, 2, cv2.LINE_AA)

    def _draw_minimap(self, img, players):
        """Top-down half court in a corner: net at the top, players as dots."""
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