"""Training-free feature measurements for evidence-conditioned optical choices.
Only geometric proposal strength is changed. All radiance follows the same optics.
"""
import cv2
import numpy as np
from bokeh.scene import resize
from bokeh.plates import ramp

W,H=896,672
SHAPE=(84,112)


def small(x):return resize(x,(W,H))
def pool(x):return cv2.resize(x,SHAPE[::-1],interpolation=cv2.INTER_AREA)


def features(image,alpha,near,far,bank):
    f=bank.s.source_focus
    a=small(alpha)
    q=small(near)*a+small(far)*(1.-a)
    x=small(image)
    g=cv2.cvtColor(x,cv2.COLOR_RGB2GRAY)
    mean=pool(g)
    scale=mean+.025
    hp=[]
    # Compare the native scales of image detail with the source blur
    # implied by the camera model. Use no prior render or target colour.
    for sigma in (.62,1.3,2.7,5.4,10.8):
        h=g-cv2.GaussianBlur(g,(0,0),sigma)
        hp.append(np.log1p(110.*np.sqrt(np.maximum(0,pool(h*h)))/scale))
    c=np.ones((9,9),'uint8')
    r0=bank.pair(0.)[0]
    coc=r0*(1.-q/f)*W/bank.wh[0]
    v=[mean,pool(x.min(2)),pool(cv2.dilate(x.max(2),c)),pool(a),pool(a*(1.-a)),
       np.tanh(pool(coc)/3.),np.log1p(pool(abs(coc))),
       np.log1p(pool(cv2.dilate(coc,c)-cv2.erode(coc,c))),
       np.log1p(pool(abs(small(near)-small(far)))*abs(r0)/f*W/bank.wh[0])]
    return np.stack(v+hp).astype('f')


def gate(image,alpha,near,far,bank,strength):
    # A far compact emitter can have a sharp boundary after clipping.
    # The residual estimator must not shrink its foreground or background
    # footprint. Freeze the original optical transport over the swept area.
    h,w=near.shape
    f=bank.s.source_focus
    x=small(image)
    bright=x.max(2)
    highlight=ramp(bright,.58,.95)
    glow=cv2.dilate(highlight,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(27,27)))
    guard=cv2.GaussianBlur(glow,(0,0),3.)
    if np.isscalar(strength):s=float(strength)
    else:s=cv2.resize(strength,(W,H),interpolation=cv2.INTER_LINEAR)
    factor=cv2.resize(1.-(1.-s)*(1.-guard),(w,h),interpolation=cv2.INTER_LINEAR)
    def shift(q):
        # Sign and order on either side of focus are preserved at a given
        # location. A common factor is applied to both visibility layers.
        return f+(q-f)*factor
    return shift(near),shift(far)
