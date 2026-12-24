"""Apply one consistent contextual role per shot track part."""

from collections import defaultdict

from .batter_ends import choose_batter_ends, correct_keeper
from .track_parts import choose_classes, partition_track

def assign_shot_roles(frames, cuts, fps):
    edges = [0,*cuts,len(frames)]
    for start,end in zip(edges,edges[1:]):
        tracks = defaultdict(list)
        for f in range(start,end):
            for det in frames[f]:
                tracks[det.track_id].append((f,det))
        parts = [p for seq in tracks.values() for p in partition_track(seq,max(3,int(fps)))]
        choose_classes(parts)
        ends = choose_batter_ends(parts,fps)
        correct_keeper(parts,ends)
        for i,p in enumerate(parts):
            role, certainty = ends.get(i,(p.label,1.0))
            scale = p.share(p.label)**0.5*(0.5+0.5*certainty)
            for d in p.observations.values():
                d.role, d.role_conf = role, round(d.conf*scale,3)
