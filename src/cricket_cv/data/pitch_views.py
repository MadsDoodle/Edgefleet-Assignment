"""Original pitch-view and shot-cut heuristics for long source clips."""

import cv2
import numpy as np

def pitch_score(frame):
    h,s,v = cv2.split(cv2.cvtColor(cv2.resize(frame,(160,90)), cv2.COLOR_BGR2HSV))
    green = (h>=30)&(h<=90)&(s>40)&(v>40)
    tan = (h>=8)&(h<30)&(s>25)&(s<190)&(v>90)
    centre = tan[27:85,64:96].mean()
    sides = np.concatenate((tan[27:85,:36],tan[27:85,-36:]),axis=1).mean()
    return min(green.mean()/.35,1)*min(centre/.3,1)*(1-min(sides/.15,1))


def shot_timeline(path):
    cap = cv2.VideoCapture(str(path))
    vfps = cap.get(cv2.CAP_PROP_FPS) or 25.
    step = max(1, round(vfps/5))
    times, scores, cuts = [], [], []
    last, i = None, 0
    while cap.grab():
        if i % step == 0:
            ok, frame = cap.retrieve()
            if not ok: break
            hsv = cv2.cvtColor(cv2.resize(frame,(160,90)),cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv],[0,1],None,[32,32],[0,180,0,256])
            cv2.normalize(hist,hist)
            cuts.append(last is not None and cv2.compareHist(last,hist,cv2.HISTCMP_BHATTACHARYYA)>.45)
            times.append(i/vfps); scores.append(pitch_score(frame)); last = hist
        i += 1
    cap.release()
    return np.array(times), np.array(scores), np.array(cuts), i/vfps


def deliveries(times,scores,cuts,total):
    if not len(times): return []
    dt = times[1]-times[0] if len(times)>1 else .2
    window = max(1,round(1/dt))
    starts = []
    for i in [0]+list(np.flatnonzero(cuts[1:])+1):
        segment = scores[i:i+window]
        if len(segment)>=.8*window and (segment>.5).mean()>=.7:
            t = float(times[i])
            if not starts or t-starts[-1]>=8: starts.append(t)
    intervals = []
    for i,s in enumerate(starts):
        next_s = starts[i+1] if i+1<len(starts) else total
        e = min(s+12,next_s-.2,total)
        if e-s>=4: intervals.append((max(0,s-.5),e))
    return intervals
