"""Bounding-box geometry used by the role solvers."""

import numpy as np

def foot(d):
    x1, y1, x2, y2 = d.box
    return np.array([(x1 + x2) / 2, y2])


def height(d):
    return d.box[3] - d.box[1]


def box_iou(a, b):
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    intersection = iw * ih
    area = lambda box: (box[2]-box[0])*(box[3]-box[1])
    return intersection / (area(a)+area(b)-intersection)
