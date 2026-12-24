"""Decode and track a complete delivery, then solve the shot roles."""

import cv2
import numpy as np
from tqdm.auto import tqdm

from .frame_roles import FrameRoles
from .shot_roles import assign_shot_roles
from .shots import CameraCuts
from .tracker import CricketTracker

def scan_video(video, weights, tracker_yaml):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f'Cannot open {video}')
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 0:
        cap.release()
        raise ValueError('Invalid video FPS')
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height_px = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    tracker, shot_detector, live_roles = CricketTracker(weights, tracker_yaml), CameraCuts(), FrameRoles()
    frames, cuts, before = [], [], []
    with tqdm(total=total or None, desc=f'Tracking {video.name}') as bar:
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if shot_detector.update(frame):
                    cuts.append(len(frames))
                    tracker.new_shot()
                    live_roles = FrameRoles()
                detections = live_roles.apply(tracker.detect(frame))
                before.append([(d.track_id,d.role) for d in detections])
                frames.append(detections)
                bar.update(1)
        finally:
            cap.release()
    assert frames, f'No decoded frames: {video}'
    assign_shot_roles(frames,cuts,fps)
    return frames,cuts,before,fps,width,height_px
