"""Draw contextual player roles and the delivery prediction."""

import cv2

from cricket_cv.activity.labels import NAMES

ROLE_COLORS = {
    'striker': (0, 200, 255), 'non_striker': (0, 140, 255), 'bowler': (80, 220, 80),
    'umpire': (255, 255, 255), 'wicketkeeper': (255, 80, 0), 'other': (160, 160, 160),
}


ROLE_TEXT = {'striker': 'Striker', 'non_striker': 'Non-Striker', 'bowler': 'Bowler',
             'umpire': 'Umpire', 'wicketkeeper': 'Keeper', 'other': 'Other'}


def label_box(img,text,x,y,color,scale):
    (w,h),base = cv2.getTextSize(text,cv2.FONT_HERSHEY_SIMPLEX,scale,1)
    y = max(y,h+4)
    cv2.rectangle(img,(x,y-h-4),(x+w+4,y+base-2),color,-1)
    lum = 0.114*color[0]+0.587*color[1]+0.299*color[2]
    cv2.putText(img,text,(x+2,y-2),cv2.FONT_HERSHEY_SIMPLEX,scale,
                (0,0,0) if lum>140 else (255,255,255),1,cv2.LINE_AA)


def draw_roles(frame,detections):
    h,w = frame.shape[:2]
    s = max(0.45,w/1600)
    for d in detections:
        color = ROLE_COLORS[d.role]
        x1,y1,x2,y2 = map(int,d.box)
        cv2.rectangle(frame,(x1,y1),(x2,y2),color,2 if d.role!='other' else 1)
        label_box(frame,f'{ROLE_TEXT[d.role]} #{d.track_id} {d.role_conf:.2f}',
                  x1,y1-2,color,0.45*s/0.6)
    x = 10
    for role in ('striker','non_striker','umpire','wicketkeeper','other'):
        name = ROLE_TEXT[role]
        label_box(frame,name,x,h-10,ROLE_COLORS[role],0.45*s/0.6)
        x += int((len(name)*9+18)*s/0.6)
    return frame


def overlay(frame,pred,idx,fps):
    h,w=frame.shape[:2]
    scale=max(.42,min(.85,w/1250))
    cv2.rectangle(frame,(0,0),(w,52),(25,25,25),-1)
    cv2.putText(frame,f"{NAMES[pred['activity']]} | {pred['activity_confidence']:.1%}",(8,22),
                cv2.FONT_HERSHEY_SIMPLEX,scale,(100,235,255),2,cv2.LINE_AA)
    cv2.putText(frame,f'Clip prediction | {idx/fps:.2f}s | Leg bye unsupported',(8,44),
                cv2.FONT_HERSHEY_SIMPLEX,scale*.7,(240,240,240),1,cv2.LINE_AA)
    return frame
