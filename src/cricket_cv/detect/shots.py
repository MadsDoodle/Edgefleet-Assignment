"""Detect hard camera cuts from colour histograms and pixel change."""

import cv2
import numpy as np

class CameraCuts:
    def __init__(self):
        self.previous = None
        self.frames_since_cut = 0

    def describe(self, frame):
        thumb = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(thumb, cv2.COLOR_BGR2HSV)
        histograms = []
        for region in np.array_split(hsv, 3, axis=1):
            hist = cv2.calcHist([np.ascontiguousarray(region)], [0, 1],
                                None, [16, 8], [0, 180, 0, 256])
            histograms.append(cv2.normalize(hist, None, alpha=1, norm_type=cv2.NORM_L1))
        gray = cv2.cvtColor(thumb, cv2.COLOR_BGR2GRAY).astype(np.float32)
        return histograms, gray

    def update(self, frame):
        current = self.describe(frame)
        previous, self.previous = self.previous, current
        self.frames_since_cut += 1
        if previous is None:
            return False
        hist_change = np.mean([cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA)
                               for a, b in zip(previous[0], current[0])])
        pixel_change = float(np.abs(previous[1] - current[1]).mean())
        cut = hist_change > 0.35 and pixel_change > 18.0 and self.frames_since_cut >= 8
        if cut:
            self.frames_since_cut = 0
        return bool(cut)
