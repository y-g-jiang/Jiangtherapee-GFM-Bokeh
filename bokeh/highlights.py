"""Camera space only. Respect missing and contradictory colour observations."""
import cv2
import numpy as np
from .chroma import lower_colour


def lift(linear):
    peak=linear.max(2)
    if peak.max()<.994:return linear
    # A shared connected shoulder must be consistent across the entire
    # lamp, including any dark or mixed regions between saturated islands.
    _,labels,stats,_=cv2.connectedComponentsWithStats((peak>.18).astype('uint8'))
    out=linear.copy()
    candidates=np.unique(labels[peak>=.994])
    for j in sorted(candidates,key=lambda j:-stats[j,4])[:256]:
        x,y,w,h,area=map(int,stats[j])
        if area<19 or area>peak.size*.045 or w*h>peak.size*.1:continue
        sl=np.s_[y:y+h,x:x+w]
        mask=labels[sl]==j
        rec=lower_colour(linear[sl],1.,mask)
        if rec.status=='supported':
            out[sl][mask]=rec.values[mask]
    return out
