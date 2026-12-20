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

Order of work for every frame (update):
    1.  match the live tracks to the points (tight gate, around the PREDICTED position)
    1b. nobody matched: was it a global court shift?
    1c. RECLAIM: a point still unmatched may belong to a live track that was not matched this
        frame (the prediction was off, so the tight gate rejected it). It is matched to the
        LAST KNOWN position with a looser gate, provided the shirt does not clearly differ.
    2.  whoever is left may inherit a LOST ID, but only a plausible one (not too far away,
        not a clearly different shirt). Otherwise a new ID is opened while below the cap.
        Otherwise the point is dropped for this frame.

IDs are never created beyond `max_ids`. A detection that cannot be matched and has no
plausible lost ID to inherit is dropped for that frame (a third person on court, a stray
false positive, or a person we are not sure about): a missing frame is better than a wrong ID.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment

_BIG = 1e6
_MAX_EVENTS = 500


class CourtTracker:
    def __init__(self, max_age_s=3.0, max_speed=9.0, gate_m=0.5, max_ids=2, predict_s=0.3,
                 app_weight=2.0, app_alpha=0.1, app_update_max=0.5, shift_consistency_m=1.5,
                 reclaim_gate_m=2.0, max_inherit_m=4.0, inherit_growth_mps=1.0,
                 app_reject=0.6):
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
        self.reclaim_gate = reclaim_gate_m   # loose gate (m) around the last known position
        self.max_inherit = max_inherit_m     # a lost ID is only inherited within this distance (m) ...
        self.inherit_growth = inherit_growth_mps   # ... which grows by this much per second beyond max_age
        self.app_reject = app_reject         # a histogram distance above this is "a different person"
        self.shifts = 0                      # how many times a global shift was applied (diagnostics)
        self.events = []                     # (t, kind, ...) for finding out why an ID changed

    # --- helpers -------------------------------------------------------------------------

    def _log(self, *event):
        if len(self.events) < _MAX_EVENTS:
            self.events.append(tuple(event))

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

    def _reclaim(self, t, live, pts, feats, valid, ids):
        """Give points that are still unmatched to live tracks that were NOT matched this frame.

        The tight gate of _match is centred on the predicted position, so a wrong prediction
        (lunge, sudden stop) rejects the right person. Here the distance is measured from the
        LAST KNOWN position, with a looser gate that grows a little with the time since the
        track was seen, and a clearly different shirt is refused. Returns how many were matched."""
        free = [k for k in live if k["t"] != t]          # live tracks nobody took this frame
        left = [i for i in range(len(pts)) if ids[i] is None]
        if not free or not left:
            return 0

        sub = pts[left]
        sub_feats = None if feats is None else feats[left]
        sub_valid = None if valid is None else valid[left]

        last = np.array([k["p"] for k in free])
        dts = np.array([t - k["t"] for k in free])
        dist = np.linalg.norm(last[:, None, :] - sub[None, :, :], axis=2)
        app = (self._app_matrix(free, sub_feats, sub_valid) if feats is not None
               else np.zeros_like(dist))

        limit = self.reclaim_gate + 0.5 * self.max_speed * dts
        cost = dist + self.app_weight * app
        cost[(dist > limit[:, None]) | (app > self.app_reject)] = _BIG

        matched = 0
        for r, c in zip(*linear_sum_assignment(cost)):
            if cost[r, c] >= _BIG:
                continue
            k = free[r]
            k["p"], k["t"], k["v"] = sub[c].copy(), t, np.zeros(2)   # the old velocity was wrong
            self._remember(k, sub_feats, sub_valid, c, app[r, c])
            ids[left[c]] = k["id"]
            self._log(round(float(t), 2), "reclaim", k["id"],
                      round(float(dist[r, c]), 2), round(float(app[r, c]), 2))
            matched += 1
        return matched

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
                self._log(round(float(t), 2), "shift")
                self._match(t, live, pts, feats, valid, ids)

        # 1c. Points still unmatched may belong to live tracks the tight gate missed
        self._reclaim(t, live, pts, feats, valid, ids)

        # 2. Whoever is left: inherit a PLAUSIBLE lost ID, else open a new ID while below the
        #    cap, else drop the point. Most confident first.
        taken = {i for i in ids if i is not None}
        order = sorted((i for i in range(n) if ids[i] is None),
                       key=lambda i: 0.0 if conf is None else -float(conf[i]))
        for i in order:
            p = pts[i]
            lost = [k for k in self.tracks.values()
                    if k["id"] not in taken and t - k["t"] > self.max_age]
            f = feats[i].copy() if feats is not None and valid[i] else None

            chosen = None
            if lost:
                app = (self._app_matrix(lost, feats, valid)[:, i] if feats is not None
                       else np.zeros(len(lost)))
                dist = np.array([np.linalg.norm(k["p"] - p) for k in lost])
                # The further past max_age a player was last seen, the further away they may
                # legitimately reappear, so a lost ID can never be locked out for good.
                beyond = np.array([max(t - k["t"] - self.max_age, 0.0) for k in lost])
                limit = self.max_inherit + self.inherit_growth * beyond
                plausible = (dist <= limit) & (app <= self.app_reject)
                if plausible.any():
                    cost = np.where(plausible, dist + self.app_weight * app, np.inf)
                    j = int(np.argmin(cost))
                    chosen = lost[j]
                    self._log(round(float(t), 2), "inherit", chosen["id"],
                              round(float(dist[j]), 2), round(float(app[j]), 2))

            if chosen is not None:
                k = chosen
                k["p"], k["t"], k["v"] = p.copy(), t, np.zeros(2)
                if f is not None:
                    k["f"] = f if k["f"] is None else k["f"]
            elif len(self.tracks) < self.max_ids:
                k = {"id": self.next_id, "p": p.copy(), "t": t, "v": np.zeros(2), "f": f}
                self.tracks[self.next_id] = k
                self.next_id += 1
                self._log(round(float(t), 2), "new", k["id"])
            else:
                self._log(round(float(t), 2), "drop")
                continue
            ids[i] = k["id"]
            taken.add(k["id"])
        return ids