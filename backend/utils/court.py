# utils/court.py
"""The court model (the "internal map"), calibration, and image <-> court conversion.

World coordinates are in metres, for ONE half court:
    x  across the court:  0 = left doubles sideline ... 6.10 = right doubles sideline
    y  away from the net: 0 = the net ... 6.70 = back boundary

How calibration works
    1. vision.pt finds the court markings. Each box is treated as a ROUGH hint, because a box
       can cover several line crossings. Its centre is matched to the centroid of the crossings
       it should cover, which gives a coarse homography. Which box is which marking is decided
       by layout rules first (assign_anchors); when the rules fail or their labelling fits the
       painted lines poorly, every plausible labelling is tried and the one whose lines fit
       best wins (best_assignment). choose_assignment does both.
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


def refine_homography(frame, H0, anchor_world, anchor_img, mask=None):
    """Returns (H, quality). quality = fraction of visible model-line points that sit on a
    painted line (within INLIER_PX). 0 means the refinement could not be done.
    `mask` is line_mask(frame) if the caller already has it (saves one pass over the frame)."""
    h, w = frame.shape[:2]
    if mask is None:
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
    """Reject homographies that fold the court, mirror it, or make it absurdly small or large.

    Mirroring: the half court is left/right symmetric, so a labelling with every left and right
    swapped fits the painted lines just as well. It is told apart by handedness: for any real
    camera looking down at the court, the corners (0,0) -> (W,0) -> (W,L) -> (0,L) run in a
    fixed rotational direction in the image (positive shoelace area, image y pointing down).
    This is the same convention the rule-based assign_anchors uses in _side()."""
    h, w = shape[:2]
    corners = np.float32([[[0, 0], [COURT_WIDTH, 0], [COURT_WIDTH, HALF_LENGTH], [0, HALF_LENGTH]]])
    p = cv2.perspectiveTransform(corners, H)[0]
    if not np.isfinite(p).all():
        return False
    contour = p.reshape(-1, 1, 2).astype(np.float32)
    if not cv2.isContourConvex(contour):
        return False
    x, y = p[:, 0].astype(np.float64), p[:, 1].astype(np.float64)
    signed_area = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    if signed_area <= 0:
        return False
    return 0.02 * w * h < signed_area < 6 * w * h


# --- Step 1b: try labellings and check them against the painted lines -----------------------

# Which anchors a detection of each class can stand for
COMPAT = {
    N_L: ("BL", "BR"),
    N_T: ("SL", "SR", "BM"),
    N_SMALL_T: ("SM",),
}

_ASSIGN_POINTS = None


def _assign_points():
    """Model-line points used to score a labelling (computed once)."""
    global _ASSIGN_POINTS
    if _ASSIGN_POINTS is None:
        _ASSIGN_POINTS = sample_model_points(step=0.15)
    return _ASSIGN_POINTS


def candidate_assignments(dets):
    """Yield every labelling {anchor name: image point} of the (up to CALIB_MAX_DETS most
    confident) detections that uses each anchor at most once and has at least 2 anchors on
    each row (short-service row S*, back row B*), so the homography is never degenerate.
    A detection may also be left unused (false positive)."""
    dets = sorted(dets, key=lambda d: -d.conf)[:cfg.CALIB_MAX_DETS]
    points = [np.array([d.x, d.y]) for d in dets]
    chosen = {}                                  # anchor name -> index of the detection

    def walk(i):
        if len(chosen) + len(dets) - i < 4:      # cannot reach 4 anchors any more
            return
        if i == len(dets):
            short = sum(name[0] == "S" for name in chosen)
            if short >= 2 and len(chosen) - short >= 2:
                yield {name: points[j] for name, j in chosen.items()}
            return
        yield from walk(i + 1)                   # leave this detection unused
        for name in COMPAT[dets[i].cls]:
            if name not in chosen:
                chosen[name] = i
                yield from walk(i + 1)
                del chosen[name]

    yield from walk(0)


def score_labelling(dist, found, H, shape):
    """How well does this labelling's homography put the model lines on painted line pixels?
    Score = fraction of visible model points within ASSIGN_INLIER_PX of a line pixel, plus a
    small bonus per marking used. None if H is unusable. Rules and search are both judged by
    this one function, so their scores can be compared."""
    if H is None or not np.isfinite(H).all() or not plausible(H, shape):
        return None
    h, w = shape[:2]
    q = cv2.perspectiveTransform(_assign_points()[None], H)[0]
    ok = (q[:, 0] >= 0) & (q[:, 0] < w) & (q[:, 1] >= 0) & (q[:, 1] < h)
    if ok.sum() < 30:
        return None
    d = map_coordinates(dist, [q[ok, 1], q[ok, 0]], order=1, mode="nearest")
    return float((d < cfg.ASSIGN_INLIER_PX).mean()) + 0.01 * len(found)


def _line_distance(frame, mask=None):
    """Distance of every pixel to the nearest painted-line pixel."""
    if mask is None:
        mask = line_mask(frame)
    return cv2.distanceTransform(255 - mask, cv2.DIST_L2, 3)


def best_assignment(frame, dets, mask=None, dist=None):
    """SEARCH: score every candidate labelling by how well the projected model lines land on
    painted line pixels, and return the best as (score, found, H), or None.
    H is the coarse world -> image homography of the winning labelling, ready for
    refine_homography. `mask` / `dist` are line_mask(frame) and its distance transform if the
    caller already has them."""
    if len(dets) < 4:
        return None
    if dist is None:
        dist = _line_distance(frame, mask)

    best = None
    for found in candidate_assignments(dets):
        names = list(found)
        H, _ = cv2.findHomography(np.float32([ANCHOR_WORLD[n] for n in names]),
                                  np.float32([found[n] for n in names]), 0)
        score = score_labelling(dist, found, H, frame.shape)
        if score is not None and (best is None or score > best[0]):
            best = (score, found, H)

    if best is None or best[0] < cfg.ASSIGN_MIN_SCORE:
        return None
    return best


def rule_assignment(frame, dets, mask=None, dist=None):
    """RULES: the layout-based assign_anchors + coarse_homography, scored with the same line
    check as the search. Returns (score, found, H) or None."""
    found = assign_anchors(dets)
    if not found:
        return None
    H = coarse_homography(found)
    if dist is None:
        dist = _line_distance(frame, mask)
    score = score_labelling(dist, found, H, frame.shape)
    if score is None or score < cfg.ASSIGN_MIN_SCORE:
        return None
    return score, found, H


def choose_assignment(frame, dets, mask=None):
    """Rules first, search only when the rules fail or score poorly (< RULE_ACCEPT_SCORE).
    When both ran, the better line fit wins. Returns (score, found, H, method) or None,
    method being "rules" or "search"."""
    dist = _line_distance(frame, mask)
    rule = rule_assignment(frame, dets, dist=dist)
    if rule is not None and rule[0] >= cfg.RULE_ACCEPT_SCORE:
        return (*rule, "rules")
    search = best_assignment(frame, dets, dist=dist)
    if search is not None and (rule is None or search[0] > rule[0]):
        return (*search, "search")
    if rule is not None:
        return (*rule, "rules")
    return None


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