# utils/court_tracker.py
"""Player tracking in court metres.

Tracking after calibration, on foot points already projected to the court, has three
advantages over tracking boxes in pixels:
    * distance gating is in metres, so it still works at low analysis frame rates,
    * camera pans do not matter (the court does not move),
    * only one half court is visible, so there are at most MAX_PLAYERS real players and a
      lost player's ID can be handed back to whoever shows up next.

Because positions come from the court matrix, a briefly wrong matrix moves everybody at
once. Two things keep the IDs right anyway:
    * APPEARANCE: every detection can carry a colour histogram of the shirt; each track keeps a
      running average and the histogram distance is added to the matching cost,
    * GLOBAL SHIFT: if no track matches but all of them moved by the same offset, the court
      moved, not the players: the tracks are moved by that offset and matched again.

IDs are never created beyond `max_ids`. A detection that cannot be matched and has no lost ID
to inherit is dropped for that frame (a third person on court, a stray false positive).
"""

import numpy as np
from scipy.optimize import linear_sum_assignment

_BIG = 1e6


class CourtTracker:
    def __init__(self, max_age_s=3.0, max_speed=9.0, gate_m=0.5, max_ids=2, predict_s=0.3,
                 app_weight=2.0, app_alpha=0.1, app_update_max=0.5, shift_consistency_m=1.5):
        self.tracks = {}                     # id -> {"id", "p" (m), "t" (s), "v" (m/s), "f" (histogram or None)}
        self.next_id = 1
        self.max_age = max_age_s
        self.max_speed = max_speed
        self.gate = gate_m
        self.max_ids = max_ids
        self.predict_s = predict_s
        self.app_weight = app_weight
        self.app_alpha = app_alpha
        self.app_update_max = app_update_max
        self.shift_consistency = shift_consistency_m
        self.shifts = 0                      # how many times a global shift was applied (diagnostics)

    # --- helpers -------------------------------------------------------------------------

    def _clip_speed(self, v):
        speed = float(np.hypot(v[0], v[1]))
        return v if speed <= self.max_speed else v * (self.max_speed / speed)

    @staticmethod
    def _valid(feats):
        """Which detections have a usable histogram (an all-zero row means 'none')."""
        return None if feats is None else feats.sum(axis=1) > 0

    def _app_matrix(self, tracks, feats, valid):
        """(tracks, detections) Bhattacharyya distance of the histograms, 0..1.
        0 where either side has no histogram: unknown appearance neither helps nor hurts."""
        out = np.zeros((len(tracks), 0 if feats is None else len(feats)))
        if feats is None:
            return out
        root = np.sqrt(feats)
        for r, k in enumerate(tracks):
            if k["f"] is None:
                continue
            bc = root @ np.sqrt(k["f"])
            out[r] = np.sqrt(np.clip(1.0 - bc, 0.0, 1.0))
        out[:, ~valid] = 0.0
        return out

    def _predict(self, t, tracks):
        dts = np.array([max(t - k["t"], 0.0) for k in tracks])
        pred = np.array([k["p"] + k["v"] * min(dt, self.predict_s) for k, dt in zip(tracks, dts)])
        return dts, pred

    def _match(self, t, live, pts, feats, valid, ids):
        """Hungarian matching of the live tracks to the points (distance to the predicted
        position + weighted appearance distance, gated by the speed limit). Returns how many
        points were matched."""
        if not live:
            return 0
        dts, pred = self._predict(t, live)
        dist = np.linalg.norm(pred[:, None, :] - pts[None, :, :], axis=2)
        app = self._app_matrix(live, feats, valid)
        cost = dist + self.app_weight * app
        cost[dist > (self.max_speed * dts + self.gate)[:, None]] = _BIG

        matched = 0
        for r, c in zip(*linear_sum_assignment(cost)):
            if cost[r, c] >= _BIG:
                continue
            k, dt = live[r], max(dts[r], 1e-3)
            k["v"] = self._clip_speed(0.5 * k["v"] + 0.5 * (pts[c] - k["p"]) / dt)
            k["p"], k["t"] = pts[c].copy(), t
            self._remember(k, feats, valid, c, app[r, c])
            ids[c] = k["id"]
            matched += 1
        return matched

    def _remember(self, k, feats, valid, c, app_distance):
        """Running average of the track's histogram (only from detections that look like it)."""
        if feats is None or not valid[c]:
            return
        if k["f"] is None:
            k["f"] = feats[c].copy()
        elif app_distance <= self.app_update_max:
            f = (1 - self.app_alpha) * k["f"] + self.app_alpha * feats[c]
            k["f"] = f / max(float(f.sum()), 1e-9)

    def _global_shift(self, t, live, pts, feats, valid):
        """No track matched, but are there at least two that all moved by the same offset?
        Then the court moved, not the players. Returns that offset (metres) or None."""
        if len(live) < 2 or len(pts) < 2:
            return None
        _, pred = self._predict(t, live)
        dist = np.linalg.norm(pred[:, None, :] - pts[None, :, :], axis=2)
        app = self._app_matrix(live, feats, valid)
        rows, cols = linear_sum_assignment(dist + self.app_weight * app)
        if len(rows) < 2:
            return None
        offsets = pts[cols] - pred[rows]
        mean = offsets.mean(axis=0)
        if np.linalg.norm(offsets - mean, axis=1).max() > self.shift_consistency:
            return None                                  # they moved differently: not a court shift
        if feats is not None and app[rows, cols].mean() > 0.6:
            return None                                  # and they do not even look like our players
        return mean

    # --- API -----------------------------------------------------------------------------

    def update(self, t, pts, conf=None, feats=None):
        """pts: (n, 2) court metres at time t (seconds, increasing between calls).
        conf: optional (n,) confidences, used to decide who gets a new/inherited ID first.
        feats: optional (n, d) appearance histograms (L1-normalised; all-zero row = unknown).
        Returns a list of n IDs; None for a point that was dropped."""
        pts = np.asarray(pts, float).reshape(-1, 2)
        n = len(pts)
        ids = [None] * n
        if n == 0:
            return ids
        feats = None if feats is None else np.asarray(feats, float).reshape(n, -1)
        valid = self._valid(feats)

        # 1. Match to the tracks seen recently
        live = [k for k in self.tracks.values() if t - k["t"] <= self.max_age]
        matched = self._match(t, live, pts, feats, valid, ids)

        # 1b. Nobody matched although the tracks are alive: did the court move?
        if not matched and live:
            offset = self._global_shift(t, live, pts, feats, valid)
            if offset is not None:
                for k in self.tracks.values():
                    k["p"] = k["p"] + offset
                self.shifts += 1
                self._match(t, live, pts, feats, valid, ids)

        # 2. Whoever is left: inherit the nearest LOST ID, else open a new ID while below the
        #    cap, else drop the point. Most confident first.
        taken = {i for i in ids if i is not None}
        order = sorted((i for i in range(n) if ids[i] is None),
                       key=lambda i: 0.0 if conf is None else -float(conf[i]))
        for i in order:
            p = pts[i]
            lost = [k for k in self.tracks.values()
                    if k["id"] not in taken and t - k["t"] > self.max_age]
            f = feats[i].copy() if feats is not None and valid[i] else None
            if lost:
                app = self._app_matrix(lost, feats, valid)[:, i] if feats is not None else 0.0
                cost = np.array([np.linalg.norm(k["p"] - p) for k in lost]) + self.app_weight * app
                k = lost[int(np.argmin(cost))]
                k["p"], k["t"], k["v"] = p.copy(), t, np.zeros(2)
                if f is not None:
                    k["f"] = f if k["f"] is None else k["f"]
            elif len(self.tracks) < self.max_ids:
                k = {"id": self.next_id, "p": p.copy(), "t": t, "v": np.zeros(2), "f": f}
                self.tracks[self.next_id] = k
                self.next_id += 1
            else:
                continue
            ids[i] = k["id"]
            taken.add(k["id"])
        return ids