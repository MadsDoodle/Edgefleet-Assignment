"""Infer batting ends using the umpire, relative depth and keeper position."""

from itertools import product

import numpy as np

from .geometry import foot, height
from .track_parts import shared_frames

def visible(parts, label, frame):
    return [p.observations[frame] for p in parts if p.label == label and frame in p.observations]


def far_evidence(a, b):
    return float(np.clip((b.box[3]-a.box[3])/(0.25*max(height(a),height(b))), -1,1))


def choose_batter_ends(parts, fps):
    bat = [i for i,p in enumerate(parts) if p.label == 'batter']
    if not bat:
        return {}
    solo = np.zeros(len(bat))
    pairs = {}
    for x,i in enumerate(bat):
        a = parts[i]
        for y in range(x+1, len(bat)):
            b = parts[bat[y]]
            overlap = shared_frames(a,b)
            if len(overlap) < 3:
                continue
            view, bowler_view, evidence, total = 0.0, 0.0, 0.0, 0.0
            for f in overlap:
                w = 0.5 ** ((f-overlap[0])/fps)
                da, db = a.observations[f], b.observations[f]
                total += w
                evidence += w*far_evidence(da,db)
                lo,hi = sorted((foot(da)[0],foot(db)[0]))
                reach = max(height(da),height(db))
                near,far = max(da.box[3],db.box[3]),min(da.box[3],db.box[3])
                for u in visible(parts,'umpire',f):
                    if lo-reach < foot(u)[0] < hi+reach:
                        view += w*np.sign(abs(u.box[3]-far)-abs(u.box[3]-near))
                for u in visible(parts,'bowler',f):
                    bowler_view += w*np.sign(abs(u.box[3]-far)-abs(u.box[3]-near))
            if view < -0.2*total or (abs(view)<=0.2*total and bowler_view < -0.4*total):
                evidence = -evidence
            for f in overlap:
                w = 0.5 ** ((f-overlap[0])/fps)
                pa,pb = foot(a.observations[f]),foot(b.observations[f])
                for k in visible(parts,'wicketkeeper',f):
                    evidence += 0.5*w*np.sign(np.linalg.norm(pb-foot(k))-np.linalg.norm(pa-foot(k)))
            pairs[x,y] = (evidence/total, len(overlap))
        votes = []
        for f,d in a.observations.items():
            if any(f in parts[j].observations for j in bat if j != i):
                continue
            for k in visible(parts,'wicketkeeper',f):
                votes.append(1.0 if np.linalg.norm(foot(d)-foot(k)) < 4*height(d) else 0.0)
            for u in visible(parts,'umpire',f):
                if abs(foot(d)[0]-foot(u)[0]) < 2*height(d) and abs(d.box[3]-u.box[3]) < 0.5*height(d):
                    votes.append(-1.0)
        if votes:
            solo[x] = np.mean(votes)*min(1.0,len(votes)/fps)

    def objective(labels):
        score = float(np.dot(labels,solo)) + 1e-3*sum(labels)
        for (x,y),(e,n) in pairs.items():
            score += e*n/fps*(labels[x]-labels[y])/2
            if labels[x] == labels[y]:
                score -= 5.0*n/fps
        return score

    if len(bat) <= 12:
        labels = max(product((1,-1),repeat=len(bat)),key=objective)
    else:
        labels = [1]*len(bat)
        changed = True
        while changed:
            changed = False
            for x in range(len(bat)):
                candidate = labels.copy()
                candidate[x] *= -1
                if objective(candidate) > objective(labels)+1e-9:
                    labels, changed = candidate, True

    result = {}
    for x,i in enumerate(bat):
        magnitude = [abs(e) for key,(e,_) in pairs.items() if x in key] + [abs(solo[x])]
        result[i] = ('striker' if labels[x]>0 else 'non_striker', min(1.0,max(magnitude)))
    return result


def correct_keeper(parts, ends):
    strikers = [parts[i] for i,(r,_) in ends.items() if r == 'striker']
    non_strikers = [parts[i] for i,(r,_) in ends.items() if r == 'non_striker']
    for k in parts:
        if k.label != 'wicketkeeper' or k.share('umpire') < 0.1:
            continue
        wrong = []
        for a,b in product(strikers,non_strikers):
            for f in k.observations.keys() & a.observations.keys() & b.observations.keys():
                y = k.observations[f].box[3]
                wrong.append(abs(y-b.observations[f].box[3]) < abs(y-a.observations[f].box[3]))
        umpire_frames = sum(bool(visible(parts,'umpire',f)) for f in k.observations)
        n = len(k.observations)
        if len(wrong)>=0.5*n and np.mean(wrong)>0.8 and umpire_frames<0.2*n:
            k.label = 'umpire'
