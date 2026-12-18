# utils/frames.py
"""Frame resizing and the cached detection-overlay drawing."""

import cv2
import numpy as np

from config import DOWNSCALE_SHORT_SIDE


def target_size(w, h):
    """Size that makes the shorter side DOWNSCALE_SHORT_SIDE (720 -> "720p").
    Works for landscape and portrait video, never enlarges, keeps sizes even."""
    if not DOWNSCALE_SHORT_SIDE or min(h, w) <= DOWNSCALE_SHORT_SIDE:
        return w, h

    scale = DOWNSCALE_SHORT_SIDE / min(h, w)
    return (max(2, int(round(w * scale / 2)) * 2),
            max(2, int(round(h * scale / 2)) * 2))


def downscale_frame(frame):
    h, w = frame.shape[:2]
    size = target_size(w, h)
    if size == (w, h):
        return frame
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)


def make_overlay(result, height, width):
    """Render a detection result ONCE into a reusable transparent layer.

    Drawing on a black and on a white canvas reveals both the colour and the
    opacity of every drawn pixel, so this works for boxes, labels, masks and
    keypoints alike. Only the drawn pixels are stored."""
    black = result.plot(img=np.zeros((height, width, 3), np.uint8))
    white = result.plot(img=np.full((height, width, 3), 255, np.uint8))

    # How much of the original video shows through: 255 = untouched, 0 = covered
    keep = cv2.subtract(white, black).reshape(-1, 3)
    drawn = np.flatnonzero((keep < 255).any(axis=1))

    return (drawn,
            keep[drawn].astype(np.uint16),
            black.reshape(-1, 3)[drawn].astype(np.uint16))


def apply_overlay(frame, overlay):
    """Blend the cached layer onto a frame (in place), touching only drawn pixels."""
    drawn, keep, colour = overlay
    pixels = frame.reshape(-1, 3)
    blended = (pixels[drawn] * keep + 127) // 255 + colour
    pixels[drawn] = np.minimum(blended, 255)