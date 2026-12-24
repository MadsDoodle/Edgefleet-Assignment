"""Online role votes, retained as the diagnostic baseline."""

from dataclasses import dataclass, field

import numpy as np

from .geometry import foot, height
from .observations import CAPS, DET_CLASSES

@dataclass
class TrackMemory:
    votes: np.ndarray = field(default_factory=lambda: np.zeros(len(DET_CLASSES)))
    end_score: float = 0.0
    seen: int = 0


class FrameRoles:
    def __init__(self):
        self.tracks = {}
        self.frame = 0
        self.view = 0.0

    def apply(self, detections):
        self.frame += 1
        probabilities = {}
        for d in detections:
            m = self.tracks.setdefault(d.track_id, TrackMemory())
            m.votes *= 0.85
            m.votes[DET_CLASSES.index(d.det_class)] += d.conf
            m.seen = self.frame
            probabilities[d.track_id] = m.votes / max(m.votes.sum(), 1e-6)
        labels, shares = {}, {}
        for role, limit in CAPS.items():
            i = DET_CLASSES.index(role)
            candidates = [d for d in detections
                          if d.track_id not in labels and probabilities[d.track_id].argmax() == i]
            candidates.sort(key=lambda d: -probabilities[d.track_id][i])
            for d in candidates[:limit]:
                labels[d.track_id] = role
                shares[d.track_id] = float(probabilities[d.track_id][i])
        for d in detections:
            if d.track_id not in labels:
                labels[d.track_id] = 'other'
                shares[d.track_id] = float(probabilities[d.track_id][DET_CLASSES.index('other')])
        batters = [d for d in detections if labels[d.track_id] == 'batter']
        keeper = next((d for d in detections if labels[d.track_id] == 'wicketkeeper'), None)
        umpires = [d for d in detections if labels[d.track_id] == 'umpire']
        if len(batters) == 2:
            a, b = batters
            near, far = max(foot(a)[1], foot(b)[1]), min(foot(a)[1], foot(b)[1])
            lo, hi = sorted([foot(a)[0], foot(b)[0]])
            reach = max(height(a), height(b))
            for u in umpires:
                x, y = foot(u)
                if lo - reach < x < hi + reach:
                    self.view = float(np.clip(self.view + np.sign(abs(y-far)-abs(y-near)), -10, 10))
            evidence = np.sign(foot(b)[1] - foot(a)[1])
            if self.view < 0:
                evidence = -evidence
            if keeper is not None:
                evidence += 0.5*np.sign(np.linalg.norm(foot(b)-foot(keeper))
                                        - np.linalg.norm(foot(a)-foot(keeper)))
            updates = [(a, evidence), (b, -evidence)]
        elif len(batters) == 1:
            d = batters[0]
            e = 0.0 if keeper is None else (1.0 if np.linalg.norm(foot(d)-foot(keeper)) < 4*height(d) else -1.0)
            updates = [(d, e)]
        else:
            updates = []
        for d, e in updates:
            m = self.tracks[d.track_id]
            m.end_score = float(np.clip(0.8*m.end_score + e, -3, 3))
        for d in detections:
            role = labels[d.track_id]
            score = d.conf * shares[d.track_id] ** 0.5
            if role == 'batter':
                end = self.tracks[d.track_id].end_score
                role = 'striker' if end >= 0 else 'non_striker'
                score *= min(1.0, 0.5 + abs(end)/2)
            d.role, d.role_conf = role, round(score, 3)
        self.tracks = {k: v for k, v in self.tracks.items() if self.frame-v.seen <= 50}
        return detections
