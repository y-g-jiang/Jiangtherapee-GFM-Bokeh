"""Carry capture uncertainty to development without altering optical RGB."""
from dataclasses import dataclass

import cv2
import numpy as np

from .scene import resize


def measured(image):
    """JTL 1.3.5 capture.loss, max over the original camera channels.

    Kept independent of the optional JTL runtime for optical-only renders.
    """
    peak=image.max(2)
    if peak.max()<=.970:return None
    x=np.clip((peak-.970)/.025,0.,1.)
    return np.rint(255*(x*x*(3-2*x))).astype('u1')


def scaled(cells,wh):
    return None if cells is None else resize(cells,wh)


@dataclass
class Clipping:
    # Input and output are byte fractions. Work buffers are floating point
    # *light* attributed to unreliable sites, not probabilities of saturation.
    cells: np.ndarray
    rear: np.ndarray = None
    near: np.ndarray = None

    def split(self,alpha):
        from .plates import ramp,extend
        weight=self.cells.astype('f')/255
        top=cv2.dilate(alpha,np.ones((5,5),'uint8'))
        rear=ramp(top,.18,.015)
        # Estimate background coverage behind occluders with the same donors
        # as the colour plate. No colour from the variance map goes into RGB.
        self.rear=extend(weight,rear).clip(0,1) if rear.any() else weight
        self.near=weight

    def combine(self,front,rear):
        # Scale by actual surviving light, so that a fully occluded lamp
        # cannot turn off local relighting on the foreground.
        if front is None:
            fraction=self.rear
        else:
            visible=self.near*front+self.rear*rear
            total=front+rear
            fraction=np.divide(visible,total,out=np.zeros_like(total),where=total>0)
        self.cells=np.rint(255*np.clip(fraction,0,1)).astype('u1')
        self.rear=self.near=None


def light_fraction(signal,attributed):
    total=signal.sum(2)
    return np.divide(attributed,total,out=np.zeros_like(total),where=total>0).clip(0,1)
