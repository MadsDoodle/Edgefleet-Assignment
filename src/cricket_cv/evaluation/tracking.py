"""Tracking consistency diagnostics (not ground-truth identity accuracy)."""



def count_end_flips(rows,cuts):
    cut_set, previous, flips = set(cuts), {}, 0
    ends = {'striker','non_striker'}
    for f,detections in enumerate(rows):
        if f in cut_set:
            previous.clear()
        for tid,role in detections:
            old = previous.get(tid)
            if old in ends and role in ends and old != role:
                flips += 1
            previous[tid] = role
    return flips
