"""Partition tracks and optimise role assignments under soft player caps."""

from dataclasses import dataclass, field
from itertools import combinations

import numpy as np

from .geometry import box_iou, height
from .observations import CAPS

@dataclass
class TrackPart:
    observations: dict = field(default_factory=dict)
    votes: dict = field(default_factory=dict)
    label: str = 'other'

    def append(self, frame, det):
        self.observations[frame] = det
        self.votes[det.det_class] = self.votes.get(det.det_class, 0.0) + det.conf

    def share(self, label):
        return self.votes.get(label, 0.0) / max(sum(self.votes.values()), 1e-6)

    def dominant(self):
        return max(self.votes, key=self.votes.get)


def partition_track(sequence, min_length):
    parts = [TrackPart()]
    previous = None
    for frame, det in sequence:
        if previous is not None and box_iou(previous.box, det.box) < 0.3:
            parts.append(TrackPart())
        parts[-1].append(frame, det)
        previous = det
    i = 1
    while i < len(parts):
        left, right = parts[i-1:i+1]
        if left.dominant() == right.dominant() or min(len(left.observations), len(right.observations)) < min_length:
            for frame, det in right.observations.items():
                left.append(frame, det)
            parts.pop(i)
        else:
            i += 1
    return parts


def shared_frames(a, b):
    return sorted(a.observations.keys() & b.observations.keys())


def choose_classes(parts):
    if not parts:
        return
    start = min(min(p.observations) for p in parts)
    end = max(max(p.observations) for p in parts)
    seen = np.zeros((len(parts), end-start+1))
    for i, p in enumerate(parts):
        seen[i, [f-start for f in p.observations]] = 1
    options = [[c for c in (*CAPS, 'other') if c == 'other' or p.share(c) >= 0.15]
               for p in parts]
    for p, allowed in zip(parts, options):
        p.label = max(allowed, key=lambda c: p.votes.get(c, 0.0))
    counts = {c: sum((seen[i] for i,p in enumerate(parts) if p.label == c),
                     np.zeros(seen.shape[1])) for c in CAPS}

    def improvement(changes):
        value = sum(parts[i].votes.get(c, 0.0)-parts[i].votes.get(parts[i].label, 0.0)
                    for i,c in changes.items())
        affected = {parts[i].label for i in changes} | set(changes.values())
        for c in affected - {'other'}:
            proposed = counts[c] + sum(seen[i]*((new == c)-(parts[i].label == c))
                                        for i,new in changes.items())
            value += np.maximum(counts[c]-CAPS[c], 0).sum()
            value -= np.maximum(proposed-CAPS[c], 0).sum()
        return value

    adjacent = [(i,j) for i,j in combinations(range(len(parts)), 2)
                if (seen[i]*seen[j]).any()]
    for _ in range(50):
        moves = [{i:c} for i,allowed in enumerate(options) for c in allowed if c != parts[i].label]
        moves += [{i:c,j:d} for i,j in adjacent for c in options[i] for d in options[j]
                  if c != parts[i].label and d != parts[j].label]
        best = max(moves, key=improvement, default=None)
        if best is None or improvement(best) <= 1e-6:
            break
        for i, new in best.items():
            old = parts[i].label
            if old != 'other':
                counts[old] -= seen[i]
            if new != 'other':
                counts[new] += seen[i]
            parts[i].label = new

    # Recover a possible second batter in a wide pitch view.
    for a in [p for p in parts if p.label == 'batter']:
        length = len(a.observations)
        if any(b is not a and b.label == 'batter' and len(shared_frames(a,b)) >= 0.3*length
               for b in parts):
            continue
        if not any(b.label in ('umpire','bowler') and len(shared_frames(a,b)) >= 0.3*length
                   for b in parts):
            continue
        candidates = [(i,b) for i,b in enumerate(parts)
                      if b.label == 'other' and b.share('batter') >= 0.25
                      and len(shared_frames(a,b)) >= 0.5*length
                      and (counts['batter']*seen[i] >= CAPS['batter']).sum() < 0.2*seen[i].sum()]
        if candidates:
            def fit(item):
                _, b = item
                gap = np.median([abs(b.observations[f].box[3]-a.observations[f].box[3])
                                 / height(a.observations[f]) for f in shared_frames(a,b)])
                return b.votes['batter']*(0.5+min(1.0,float(gap)))
            i, b = max(candidates, key=fit)
            b.label = 'batter'
            counts['batter'] += seen[i]
