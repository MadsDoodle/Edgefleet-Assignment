"""Perceptual duplicate screening and source-balanced clip selection."""

from collections import defaultdict
import random

import numpy as np

from cricket_cv.files import sha256_file
from .candidates import CLASSES

def fingerprint(row):
    import cv2

    cap=cv2.VideoCapture(row['source_file']); bits=[]
    for pos in np.linspace(.15,.85,5):
        t=row['start_time']+pos*(row['end_time']-row['start_time'])
        cap.set(cv2.CAP_PROP_POS_MSEC,t*1000); ok,frame=cap.read()
        if not ok: cap.release(); return None
        g=cv2.resize(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY),(9,8))
        bits.append((g[:,1:]>g[:,:-1]).flatten())
        g=np.fliplr(g); bits.append((g[:,1:]>g[:,:-1]).flatten())
    cap.release()
    return np.array(bits[::2]),np.array(bits[1::2])


def deduplicate(approved):
    from tqdm.auto import tqdm

    hash_cache, kept, signatures, duplicates, seen, rejected = {}, [], [], [], {}, []
    for row in tqdm(sorted(approved, key=lambda r: -r['force_test']), desc='Duplicate screening'):
        path = row['source_file']
        if path not in hash_cache:
            hash_cache[path] = sha256_file(path)
        key = (hash_cache[path], round(row['start_time'], 2), round(row['end_time'], 2))
        sig = fingerprint(row)
        if sig is None:
            rejected.append({'clip_id': row['clip_id'], 'reason': 'failed fingerprint read'})
            continue
        match = seen.get(key)
        if match is None:
            for other, osig in zip(kept, signatures):
                if abs((row['end_time'] - row['start_time']) -
                       (other['end_time'] - other['start_time'])) > .3:
                    continue
                if min(np.mean(sig[0] != osig[0]), np.mean(sig[0] != osig[1])) <= .035:
                    match = other
                    break
        if match is not None:
            duplicates.append({'removed': row['clip_id'], 'kept': match['clip_id'],
                               'label': row['label'], 'kept_label': match['label']})
            if row['force_test']:
                match['force_test'] = 1
            continue
        kept.append(row)
        signatures.append(sig)
        seen[key] = row

    forced_groups = {r['match_id'] for r in approved if r['force_test']}
    for row in kept:
        row['force_test'] = int(row['match_id'] in forced_groups or row['force_test'])
    return kept, duplicates, rejected


def select_by_source(kept, targets, total=400, seed=42):
    rng = random.Random(seed)

    def round_robin(items):
        buckets = defaultdict(list)
        for row in items:
            buckets[row['force_test'], row['source']].append(row)
        for bucket in buckets.values():
            rng.shuffle(bucket)
        result = []
        while any(buckets.values()):
            for key in sorted(buckets):
                if buckets[key]:
                    result.append(buckets[key].pop())
        return result

    selected, rest = [], []
    for label in CLASSES:
        pool = round_robin([r for r in kept if r['label'] == label])
        selected.extend(pool[:targets[label]])
        rest.extend(pool[targets[label]:])
    selected.extend(round_robin(rest)[:max(0, total - len(selected))])
    return selected
