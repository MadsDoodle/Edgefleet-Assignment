"""Shared detector labels and tracked observations."""

from dataclasses import dataclass

DET_CLASSES = ['batter', 'wicketkeeper', 'umpire', 'other', 'bowler']


CAPS = {'batter': 2, 'wicketkeeper': 1, 'umpire': 2, 'bowler': 1}


@dataclass
class Observation:
    track_id: int
    box: tuple
    det_class: str
    conf: float
    role: str = 'other'
    role_conf: float = 0.0
