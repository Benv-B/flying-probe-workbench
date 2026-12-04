"""Compare segmentation on saved pixels only; never opens a camera or machine."""
import json, sys
from pathlib import Path
import cv2
import numpy as np
root=Path.home()/"flying_probe_vision"
sys.path.insert(0,str(root))
import locate
frame=cv2.imread(str(root/"snapshots/global_20261203_211148_1920x1080.png"))
bg=cv2.imread(str(root/"global_background.png"))
cfg=json.loads((root/"global_settings.json").read_text())["locate"]
cfg.update(min_area_pct=.1,max_area_pct=2)
small,scale=locate._shrink(frame)
small_bg,_=locate._shrink(bg)
cal=json.loads((root/"global_calibration.json").read_text())
roi=np.zeros(small.shape[:2],np.uint8)
polygon=cv2.convexHull(np.array([p["px"] for p in cal["points"]],np.float32)*scale)
cv2.fillConvexPoly(roi,np.round(polygon).astype(np.int32),255)
out=[]
for mode in ["background","color"]:
    for threshold in ([20,30,40,50,65,80,100] if mode=="background" else [1]):
        for blur in [1,3,5,9]:
            c={**cfg,"mode":mode,"diff_threshold":threshold,"blur":blur,"hsv_lo":[90,30,30],"hsv_hi":[145,255,255]}
            for crop in [False,True]:
                mask=locate.segment(small,c,small_bg)
                if crop: mask=cv2.bitwise_and(mask,roi)
                contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                contours=[p for p in contours if .001*mask.size<=cv2.contourArea(p)<=.02*mask.size]
                if not contours:continue
                cnt=max(contours,key=cv2.contourArea)
                box=cv2.minAreaRect(cnt)
                center=np.array(box[0])/scale
                distance=float(np.linalg.norm(center-[997,349]))
                out.append({"mode":mode,"threshold":threshold,"blur":blur,"roi":crop,"center":center.round(1).tolist(),"size":(np.array(box[1])/scale).round(1).tolist(),"area_pct":round(cv2.contourArea(cnt)/mask.size*100,3),"distance":round(distance,1)})
out.sort(key=lambda x:x["distance"])
print(json.dumps(out[:16],indent=2))
print("hsv samples",[(xy,np.median(cv2.cvtColor(frame[y-3:y+4,x-3:x+4],cv2.COLOR_BGR2HSV).reshape(-1,3),axis=0).tolist()) for xy in [(970,310),(956,365),(990,350),(1035,307)] for x,y in [xy]])
