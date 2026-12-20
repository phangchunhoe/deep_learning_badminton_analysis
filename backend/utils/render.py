# utils/render.py
"""Export: draws a stored analysis (the JSON from /analysis) onto the video.

No detection is run. ReplayAnalyzer has the same three members as every analyzer
(batch_size, start, analyze), so utils.pipeline.run_pipeline reads the video, applies the
overlays and encodes it exactly as before, but the "analysis" is just a lookup in the JSON.
"""

import cv2
import numpy as np

from utils import pose_config as cfg
from utils.court import COURT_WIDTH, HALF_LENGTH, SEGMENTS
from utils.frames import make_overlay_from_drawer

PALETTE = [(60, 76, 231), (113, 204, 46), (219, 152, 52), (15, 196, 241),
           (182, 89, 155), (156, 188, 26), (34, 126, 230), (193, 182, 52)]      # BGR
FONT = cv2.FONT_HERSHEY_SIMPLEX

# One colour per detection class (BGR). Same colours as DET_COLOURS in Analysis.jsx.
DET_PALETTE = [(255, 229, 0), (0, 234, 255), (129, 64, 255),
               (3, 255, 118), (0, 145, 255), (251, 64, 224)]


def _unit(img):
    """Scale factor so lines and text keep the same relative size at any resolution."""
    return img.shape[0] / 720.0

def _pt(p):
    return int(round(float(p[0]))), int(round(float(p[1])))


class ReplayAnalyzer:
    batch_size = 1

    def __init__(self, data, layers):
        """data: the /analysis JSON. layers: {"detections", "players", "court", "minimap"}."""
        self.frames = {rec["frame"]: rec for rec in data["frames"]}
        self.classes = data.get("classes", [])
        self.layers = layers
        self.width, self.height = data["frame_size"]

        # Court -> image matrix of the latest frame that had one. Used as the fallback for
        # frames without a record (the reference-view matrix, identity camera motion).
        self._H = np.float64(data["calibration"]["h_court_to_img"])

    # --- pipeline interface -------------------------------------------------------------

    def start(self, fps, frame_interval):
        pass

    def analyze(self, frames, indices):
        overlays = []
        for frame, index in zip(frames, indices):
            record = self.frames.get(index)         # None: this frame has no stored analysis
            if record and "H" in record:
                self._H = np.float64(record["H"]).reshape(3, 3)
            H = self._H
            height, width = frame.shape[:2]
            overlays.append(make_overlay_from_drawer(
                lambda img, record=record, H=H: self._draw(img, record, H), height, width))
        return overlays

    # --- drawing ------------------------------------------------------------------------

    @staticmethod
    def _court_lines(H):
        """The painted-line model projected into the image with this frame's matrix."""
        lines = []
        for x1, y1, x2, y2 in SEGMENTS:
            a, b = cv2.perspectiveTransform(np.float32([[[x1, y1], [x2, y2]]]), H)[0]
            lines.append((_pt(np.clip(a, -50000, 50000)), _pt(np.clip(b, -50000, 50000))))
        return lines

    def _draw(self, img, record, H):
        if self.layers.get("court"):
            for a, b in self._court_lines(H):
                cv2.line(img, a, b, (255, 220, 0), 1, cv2.LINE_AA)

        players = record["players"] if record else []
        if record and self.layers.get("detections"):
            unit = _unit(img)
            box_thickness = max(3, round(4 * unit))
            for cls, conf, x1, y1, x2, y2 in record["det"]:
                colour = DET_PALETTE[cls % len(DET_PALETTE)]
                cv2.rectangle(img, _pt((x1, y1)), _pt((x2, y2)), colour, box_thickness, cv2.LINE_AA)
                name = self.classes[cls] if 0 <= cls < len(self.classes) else str(cls)
                self._draw_chip(img, f"{name} {conf:.2f}", _pt((x1, y1)), colour, unit)

        if self.layers.get("players"):
            for p in players:
                self._draw_player(img, p)
        if self.layers.get("minimap"):
            self._draw_minimap(img, players)
        return img

    @staticmethod
    def _colour(player):
        return PALETTE[(player["id"] or 0) % len(PALETTE)]

    @staticmethod
    def _draw_chip(img, text, top_left, colour, unit):
        """Label on a solid coloured chip, placed above the box (inside it at the top edge)."""
        scale = max(0.6, 0.8 * unit)
        thickness = max(2, round(2 * unit))
        pad = max(3, round(5 * unit))

        (tw, th), baseline = cv2.getTextSize(text, FONT, scale, thickness)
        chip_w = tw + 2 * pad
        chip_h = th + baseline + 2 * pad

        x, y = top_left
        top = y - chip_h if y - chip_h >= 0 else y
        x = max(0, min(x, img.shape[1] - chip_w))

        cv2.rectangle(img, (x, top), (x + chip_w, top + chip_h), colour, -1)
        cv2.putText(img, text, (x + pad, top + pad + th), FONT, scale, (0, 0, 0), thickness, cv2.LINE_AA)

    def _draw_player(self, img, p):
        unit = _unit(img)
        colour = self._colour(p)
        x1, y1, x2, y2 = p["box"]
        cv2.rectangle(img, _pt((x1, y1)), _pt((x2, y2)), colour, max(4, round(5 * unit)), cv2.LINE_AA)

        foot = ((x1 + x2) / 2, y2)
        cv2.circle(img, _pt(foot), max(6, round(9 * unit)), (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(img, _pt(foot), max(4, round(6 * unit)), (0, 255, 255), -1, cv2.LINE_AA)

        label = f"P{p['id']}  {p['x']:.2f}, {p['y']:.2f} m"
        scale = max(0.7, 0.9 * unit)
        lx, ly = _pt((x1, y1))
        pos = (lx, max(round(28 * unit), ly - round(10 * unit)))
        cv2.putText(img, label, pos, FONT, scale, (0, 0, 0), max(5, round(6 * unit)), cv2.LINE_AA)
        cv2.putText(img, label, pos, FONT, scale, colour, max(2, round(2.5 * unit)), cv2.LINE_AA)

    def _draw_minimap(self, img, players):
        """Top-down half court in a corner: net at the top, players as dots."""
        pad = 0.5
        map_w = int(self.width * cfg.MINIMAP_WIDTH_FRAC)
        scale = map_w / (COURT_WIDTH + 2 * pad)
        map_h = int((HALF_LENGTH + 2 * pad) * scale)
        ox = 12 if "left" in cfg.MINIMAP_CORNER else self.width - map_w - 12
        oy = 12 if "top" in cfg.MINIMAP_CORNER else self.height - map_h - 12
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