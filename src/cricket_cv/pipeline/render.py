"""Render an annotated video and write frame and detection tables."""

from collections import Counter
import subprocess

import cv2
import pandas as pd
from tqdm.auto import tqdm

from cricket_cv.detect.video import scan_video
from cricket_cv.evaluation.tracking import count_end_flips
from .overlay import draw_roles, overlay

def render(video,pred,detector,tracker_yaml,out):
    frames,cuts,before,fps,w,h=scan_video(video,detector,tracker_yaml)
    cap=cv2.VideoCapture(str(video))
    raw=out/'raw_render.mp4'
    writer=cv2.VideoWriter(str(raw),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError('VideoWriter failed')
    json_frames=[]; detections=[]; frame_rows=[]; shot=0; cuts_set=set(cuts)
    base=dict(activity=pred['activity'],activity_confidence=pred['activity_confidence'])
    try:
        for i,ds in enumerate(tqdm(frames,desc='Render')):
            ok,img=cap.read()
            if not ok: raise RuntimeError(f'Video stopped decoding at {i}')
            shot+=int(i in cuts_set)
            meta=dict(frame_id=i,timestamp_s=round(i/fps,4),shot_id=shot,**base)
            entries=[]; live=dict(before[i])
            for d in ds:
                box=[round(float(v),2) for v in d.box]
                e=dict(track_id=int(d.track_id),role=d.role,role_confidence=float(d.role_conf),
                       detector_class=d.det_class,detection_confidence=float(d.conf),
                       framewise_role=live.get(d.track_id),bbox_xyxy=box)
                entries.append(e)
                flat={k:v for k,v in e.items() if k!='bbox_xyxy'}
                detections.append({**meta,**flat,**dict(zip(['x1','y1','x2','y2'],box))})
            frame_rows.append({**meta,'detections':len(ds),**{f'p_{k}':v for k,v in pred['probabilities'].items()}})
            json_frames.append({**meta,'detections':entries})
            writer.write(overlay(draw_roles(img,ds),pred,i,fps))
    finally:
        cap.release();writer.release()
    final=out/'annotated.mp4'
    subprocess.run(['ffmpeg','-y','-loglevel','error','-i',str(raw),'-an','-c:v','libx264',
                    '-vf','pad=ceil(iw/2)*2:ceil(ih/2)*2','-pix_fmt','yuv420p','-crf','22',
                    '-movflags','+faststart',str(final)],check=True)
    raw.unlink()
    cols=['frame_id','timestamp_s','shot_id','activity','activity_confidence','track_id','role','role_confidence',
          'detector_class','detection_confidence','framewise_role','x1','y1','x2','y2']
    pd.DataFrame(detections,columns=cols).to_csv(out/'detections.csv',index=False)
    pd.DataFrame(frame_rows).to_csv(out/'frames.csv',index=False)
    after=[[(d.track_id,d.role) for d in row] for row in frames]
    summary=dict(video=video.name,fps=float(fps),frames=len(frames),width=w,height=h,camera_cuts=len(cuts),
                 cut_frames=cuts,detections=len(detections),unique_tracks=len({d.track_id for row in frames for d in row}),
                 detection_coverage=sum(bool(row) for row in frames)/len(frames),
                 roles=dict(Counter(d.role for row in frames for d in row)),
                 framewise_end_flips=count_end_flips(before,cuts),shotwise_end_flips=count_end_flips(after,cuts),**pred)
    return summary,json_frames
