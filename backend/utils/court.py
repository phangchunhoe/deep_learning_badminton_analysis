# utils/court.py
"""The court model (the "internal map"), calibration, and image <-> court conversion.

World coordinates are in metres, for ONE half court:
    x  across the court:  0 = left doubles sideline ... 6.10 = right doubles sideline
    y  away from the net: 0 = the net ... 6.70 = back boundary

How calibration works
    1. vision.pt finds the court markings. Each box is treated as a ROUGH hint, because a box
       can cover several line crossings. Its centre is matched to the centroid of the crossings
       it should cover, which gives a coarse homography.
    2. That homography is refined by aligning the whole line model with the painted-line pixels
       (hundreds of pixels instead of six box centres), which gives a sub-pixel fit.
    3. Several frames are combined with a median, so one bad frame cannot spoil the result.
"""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares

from utils import pose_config as cfg

# --- BWF dimensions, in metres ------------------------------------------------------------
COURT_WIDTH = 6.10                          # doubles width
HALF_LENGTH = 6.70                          # net to back boundary
SINGLES_INSET = (6.10 - 5.18) / 2           # doubles sideline to singles sideline = 0.46
SHORT_SERVICE = 1.98                        # net to short service line
LONG_SERVICE = HALF_LENGTH - 0.76           # doubles long service line = 5.94
CENTRE_X = COURT_WIDTH / 2                  # 3.05

# Every painted line as (x1, y1, x2, y2)
SEGMENTS = [
    (0, SHORT_SERVICE, COURT_WIDTH, SHORT_SERVICE),
    (0, LONG_SERVICE, COURT_WIDTH, LONG_SERVICE),
    (0, HALF_LENGTH, COURT_WIDTH, HALF_LENGTH),
    (0, 0, 0, HALF_LENGTH),
    (SINGLES_INSET, 0, SINGLES_INSET, HALF_LENGTH),
    (COURT_WIDTH - SINGLES_INSET, 0, COURT_WIDTH - SINGLES_INSET, HALF_LENGTH),
    (COURT_WIDTH, 0, COURT_WIDTH, HALF_LENGTH),
    (CENTRE_X, SHORT_SERVICE, CENTRE_X, HALF_LENGTH),
]

# What each detection box is assumed to be centred on: the centroid of the line crossings
# inside it (see the labelled example image).
#   SL / SM / SR : short-service-line row, left / middle / right
#   BL / BM / BR : back row (long service line + back boundary), left / middle / right
_BACK_ROW_Y = (LONG_SERVICE + HALF_LENGTH) / 2
ANCHOR_WORLD = {
    "SL": (SINGLES_INSET / 2, SHORT_SERVICE),
    "SM": (CENTRE_X, SHORT_SERVICE),
    "SR": (COURT_WIDTH - SINGLES_INSET / 2, SHORT_SERVICE),
    "BL": (SINGLES_INSET / 2, _BACK_ROW_Y),
    "BM": (CENTRE_X, _BACK_ROW_Y),
    "BR": (COURT_WIDTH - SINGLES_INSET / 2, _BACK_ROW_Y),
}


def _norm(name):
    """'L_cross' / 'l cross' / 'L-Cross' -> 'lcross'"""
    return "".join(ch for ch in str(name).lower() if ch.isalnum())


N_L, N_T, N_SMALL_T = _norm(cfg.CLASS_L), _norm(cfg.CLASS_T), _norm(cfg.CLASS_SMALL_T)
KEYPOINT_CLASSES = {N_L, N_T, N_SMALL_T}


class CalibrationError(RuntimeError):
    """The court could not be located. The message is safe to show to the user."""


# --- Model helpers --------------------------------------------------------------------------

def sample_model_points(step=0.03, min_y=0.4):
    """Dense points (metres) along every painted line. Points closer to the net than min_y are
    left out, because the net and its tape sit there."""
    pts = []
    for x1, y1, x2, y2 in SEGMENTS:
        n = max(2, int(np.hypot(x2 - x1, y2 - y1) / step))
        t = np.linspace(0.0, 1.0, n)
        p = np.stack([x1 + (x2 - x1) * t, y1 + (y2 - y1) * t], axis=1)
        pts.append(p[p[:, 1] >= min_y])
    return np.concatenate(pts).astype(np.float32)


def court_zone(y):
    """Front / mid / rear third of the half court."""
    if y < HALF_LENGTH / 3:
        return "front"
    if y < 2 * HALF_LENGTH / 3:
        return "mid"
    return "rear"


# --- Step 1: which detection is which -------------------------------------------------------

@dataclass
class Det:
    cls: str
    x: float
    y: float
    conf: float


def detections_from_result(result):
    """Court-marking detections (box centres) from one vision.pt result."""
    out = []
    if result.boxes is None or len(result.boxes) == 0:
        return out
    xyxy = result.boxes.xyxy.cpu().numpy()
    cls = result.boxes.cls.cpu().numpy().astype(int)
    conf = result.boxes.conf.cpu().numpy()
    for (x1, y1, x2, y2), c, p in zip(xyxy, cls, conf):
        name = _norm(result.names[int(c)])
        if name in KEYPOINT_CLASSES and p >= cfg.CALIB_MIN_CONF:
            out.append(Det(name, float((x1 + x2) / 2), float((y1 + y2) / 2), float(p)))
    return out


def _best(dets, cls, n):
    picked = sorted((d for d in dets if d.cls == cls), key=lambda d: -d.conf)[:n]
    return [np.array([d.x, d.y]) for d in picked]


def _side(point, origin, axis):
    """'L' or 'R' of the centre line (axis = from the net end toward the back end), as seen
    from the back of the court. Using the axis makes this work for any camera direction."""
    r = point - origin
    return "R" if axis[0] * r[1] - axis[1] * r[0] < 0 else "L"


def assign_anchors(dets):
    """Decide which detection belongs to which anchor, from the classes and their layout.
    Returns {anchor name: image point} or None when too little was found."""
    small = _best(dets, N_SMALL_T, 1)
    ls = _best(dets, N_L, 2)
    ts = _best(dets, N_T, 3)
    if not small or len(ls) < 2:
        return None

    sm = small[0]
    mid = (ls[0] + ls[1]) / 2
    gap = float(np.linalg.norm(ls[0] - ls[1]))
    found = {"SM": sm}

    # The T in the middle of the back row is the one closest to the midpoint of the two corners
    bm = None
    if ts:
        k = int(np.argmin([np.linalg.norm(t - mid) for t in ts]))
        if np.linalg.norm(ts[k] - mid) < 0.2 * gap:
            bm = ts.pop(k)
            found["BM"] = bm

    axis = (bm if bm is not None else mid) - sm
    if np.linalg.norm(axis) < 1e-6:
        return None

    for corner in ls:
        name = "B" + _side(corner, sm, axis)
        if name in found:
            return None                     # both corners on the same side: bad detections
        found[name] = corner
    for t in ts:                            # what is left are the Ts on the short service line
        found.setdefault("S" + _side(t, sm, axis), t)

    return found if len(found) >= 4 else None


def coarse_homography(found):
    """World (m) -> image (px) from the box centres alone. Rough, but a good starting point."""
    if len(found) < 4:
        return None
    names = list(found)
    world = np.float32([ANCHOR_WORLD[n] for n in names])
    image = np.float32([found[n] for n in names])
    H, _ = cv2.findHomography(world, image, cv2.RANSAC, 12.0)
    return H


# --- Step 2: refine against the painted lines -----------------------------------------------

def line_mask(frame):
    """Binary mask (0/255) of thin, bright lines."""
    h = frame.shape[0]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    bright = cv2.inRange(hsv, (0, 0, cfg.LINE_MIN_VALUE), (180, cfg.LINE_MAX_SATURATION, 255))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    k = max(9, (int(h * 0.02) // 2) * 2 + 1)            # larger than the line thickness
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return cv2.bitwise_and(bright, (tophat > cfg.LINE_TOPHAT_MIN).astype(np.uint8) * 255)


def _band_mask(H, shape, thickness):
    """A thick drawing of the model lines: only line pixels near where the lines should be count."""
    band = np.zeros(shape[:2], np.uint8)
    for x1, y1, x2, y2 in SEGMENTS:
        p = cv2.perspectiveTransform(np.float32([[[x1, y1], [x2, y2]]]), H)[0]
        p = np.clip(np.round(p), -50000, 50000).astype(int)
        cv2.line(band, tuple(p[0]), tuple(p[1]), 255, thickness)
    return band


def _inside(points, size):
    w, h = size
    return (points[:, 0] >= 0) & (points[:, 0] < w) & (points[:, 1] >= 0) & (points[:, 1] < h)


def _optimise(H, dist, pts, anchor_world, anchor_img, size):
    """Move the 8 homography parameters so the model lines sit on the line pixels."""
    projected = cv2.perspectiveTransform(pts[None], H)[0]
    pts_in = pts[_inside(projected, size)]
    if len(pts_in) < 50:
        return H
    aw = np.float32(anchor_world)[None]
    ai = np.float32(anchor_img)

    def residual(p):
        Hc = np.append(p, 1.0).reshape(3, 3)
        q = cv2.perspectiveTransform(pts_in[None], Hc)[0]
        line = map_coordinates(dist, [q[:, 1], q[:, 0]], order=1, mode="nearest")
        a = cv2.perspectiveTransform(aw, Hc)[0]
        return np.concatenate([line, (a - ai).ravel() * cfg.ANCHOR_WEIGHT])

    p0 = (H / H[2, 2]).ravel()[:8]
    sol = least_squares(residual, p0, loss="soft_l1", f_scale=2.0, x_scale="jac", max_nfev=60)
    return np.append(sol.x, 1.0).reshape(3, 3)


def refine_homography(frame, H0, anchor_world, anchor_img):
    """Returns (H, quality). quality = fraction of visible model-line points that sit on a
    painted line (within INLIER_PX). 0 means the refinement could not be done."""
    h, w = frame.shape[:2]
    mask = line_mask(frame)
    pts = sample_model_points()
    H = H0.copy()
    dist = None
    for fraction in cfg.REFINE_BANDS:
        band = _band_mask(H, frame.shape, max(3, int(fraction * h)))
        near = cv2.bitwise_and(mask, band)
        if cv2.countNonZero(near) < cfg.MIN_LINE_PIXELS:
            return H0, 0.0
        dist = cv2.distanceTransform(255 - near, cv2.DIST_L2, 3)
        H = _optimise(H, dist, pts, anchor_world, anchor_img, (w, h))

    projected = cv2.perspectiveTransform(pts[None], H)[0]
    inside = _inside(projected, (w, h))
    if inside.sum() < 50:
        return H, 0.0
    d = map_coordinates(dist, [projected[inside][:, 1], projected[inside][:, 0]],
                        order=1, mode="nearest")
    return H / H[2, 2], float((d < cfg.INLIER_PX).mean())


def plausible(H, shape):
    """Reject homographies that fold the court or make it absurdly small or large."""
    h, w = shape[:2]
    corners = np.float32([[[0, 0], [COURT_WIDTH, 0], [COURT_WIDTH, HALF_LENGTH], [0, HALF_LENGTH]]])
    p = cv2.perspectiveTransform(corners, H)[0]
    if not np.isfinite(p).all():
        return False
    contour = p.reshape(-1, 1, 2).astype(np.float32)
    if not cv2.isContourConvex(contour):
        return False
    area = abs(cv2.contourArea(contour))
    return 0.02 * w * h < area < 6 * w * h


# --- Step 3: combine frames into one calibration --------------------------------------------

@dataclass
class Calibration:
    H_world_to_img: np.ndarray
    H_img_to_world: np.ndarray
    quality: float
    frames_used: int
    frames_tried: int
    camera_static: bool
    spread_px: float
    image_size: tuple            # (width, height) of the processed frames

    def to_court(self, points_px):
        """Image pixels (N, 2) -> court metres (N, 2)."""
        pts = np.float32(points_px).reshape(1, -1, 2)
        return cv2.perspectiveTransform(pts, self.H_img_to_world)[0]

    def to_image(self, points_m):
        """Court metres (N, 2) -> image pixels (N, 2)."""
        pts = np.float32(points_m).reshape(1, -1, 2)
        return cv2.perspectiveTransform(pts, self.H_world_to_img)[0]

    def info(self):
        return {
            "quality": round(self.quality, 3),
            "frames_used": self.frames_used,
            "frames_tried": self.frames_tried,
            "camera_static": self.camera_static,
            "spread_px": round(self.spread_px, 2),
            "image_size": list(self.image_size),
            "h_img_to_court": self.H_img_to_world.tolist(),
        }


def combine(candidates, shape, tried):
    """candidates: list of (quality, H). The median of where each model point lands in the
    image is robust to a bad frame; the final H is fitted to those median positions."""
    h, w = shape[:2]
    world = sample_model_points(step=0.2, min_y=0.0)
    projected = np.stack([cv2.perspectiveTransform(world[None], H)[0] for _, H in candidates])
    median = np.median(projected, axis=0)
    spread = float(np.percentile(np.linalg.norm(projected - median, axis=2), 90))
    H, _ = cv2.findHomography(world, median.astype(np.float32), 0)
    if H is None:
        raise CalibrationError("The court markings were found but could not be fitted.")
    H = H / H[2, 2]
    return Calibration(
        H_world_to_img=H,
        H_img_to_world=np.linalg.inv(H),
        quality=float(np.median([q for q, _ in candidates])),
        frames_used=len(candidates),
        frames_tried=tried,
        camera_static=spread < cfg.STATIC_TOLERANCE * float(np.hypot(w, h)),
        spread_px=spread,
        image_size=(w, h),
    )


def sample_frames(path, total_frames, count):
    """Frames spread across the video, downscaled exactly like the main pipeline does."""
    from utils.frames import downscale_frame     # imported here so this module is easy to test

    cap = cv2.VideoCapture(str(path))
    frames = []
    try:
        for position in np.linspace(0.02, 0.98, count) * total_frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(position))
            ok, frame = cap.read()
            if ok:
                frames.append(downscale_frame(frame))
    finally:
        cap.release()
    return frames


def calibrate(path, total_frames):
    """Find the court in a video. Assumes a fixed camera (the result is one homography)."""
    from utils.backend import batch_size, predict_frames    # imported here: loads vision.pt

    frames = sample_frames(path, total_frames, cfg.CALIB_FRAMES)
    if not frames:
        raise CalibrationError("Could not read frames from the video to find the court.")

    results = []
    for i in range(0, len(frames), batch_size):
        results.extend(predict_frames(frames[i:i + batch_size]))

    assigned, candidates = 0, []
    for frame, result in zip(frames, results):
        found = assign_anchors(detections_from_result(result))
        if not found:
            continue
        assigned += 1
        H0 = coarse_homography(found)
        if H0 is None:
            continue
        names = list(found)
        H, quality = refine_homography(frame, H0,
                                       [ANCHOR_WORLD[n] for n in names],
                                       [found[n] for n in names])
        if quality >= cfg.MIN_QUALITY and plausible(H, frame.shape):
            candidates.append((quality, H))

    if not candidates:
        seen = sorted(set(results[0].names.values())) if results else []
        raise CalibrationError(
            f"Could not locate the court reliably: {assigned} of {len(frames)} sampled frames "
            f"had a usable set of court markings and none passed the line-alignment check. "
            f"Make sure the whole half court is visible. Classes known to the model: {seen}.")

    return combine(candidates, frames[0].shape, len(frames))