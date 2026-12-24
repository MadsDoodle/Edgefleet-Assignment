"""YOLO11m and ByteTrack, with shot-local identity resets."""

from .observations import DET_CLASSES, Observation

class CricketTracker:
    def __init__(self, weights, tracker_yaml):
        from ultralytics import YOLO

        self.model = YOLO(str(weights))
        self.tracker_yaml=tracker_yaml
        assert list(self.model.names.values())==['batter','wicketkeeper','umpire','other']
        self.offset = self.max_id = 0

    def new_shot(self):
        self.offset = self.max_id
        predictor = getattr(self.model, 'predictor', None)
        for tracker in getattr(predictor, 'trackers', []) or []:
            tracker.reset()

    def detect(self, frame):
        r = self.model.track(frame, persist=True, conf=0.25, imgsz=960,
                             tracker=str(self.tracker_yaml), agnostic_nms=True,
                             verbose=False, device=0)[0]
        boxes = r.boxes
        if boxes is None or boxes.id is None:
            return []
        output = []
        for box, cls, conf, tid in zip(boxes.xyxy.cpu().numpy(), boxes.cls.cpu().numpy(),
                                        boxes.conf.cpu().numpy(), boxes.id.cpu().numpy()):
            name = self.model.names[int(cls)].lower()
            if name not in DET_CLASSES:
                continue
            unique_id = int(tid) + self.offset
            self.max_id = max(unique_id, self.max_id)
            output.append(Observation(unique_id, tuple(float(x) for x in box),
                                      name, float(conf)))
        return output
