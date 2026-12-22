"""Radiometric reconstruction on linear, black-subtracted camera samples."""
import cv2
import numpy as np

# Allowance near sensor white on a demosaiced sample, also used in chroma.py.
WHITE = .994


def _moments(y, peak, missing):
    """Local colour mean and uncertainty. Use normalized convolution at
    successively coarser scales to propagate observed colour into holes.
    Each added sample carries both its first and its second colour moment.
    """
    # Dark pixels have little colour information. Near the ADC ceiling
    # demosaicing also mixes censored and uncensored samples.
    weight = (4*peak.clip(0,1)*(1-peak.clip(0,1)))**2
    weight[missing] = 0.
    c = np.maximum(y,0.) / np.maximum(peak[...,None],1.e-7)
    second = (c*c).sum(-1)
    data = np.concatenate([c, second[...,None], np.ones_like(peak[...,None])], 2)
    data *= weight[...,None]
    iy, ix = np.nonzero(missing)
    estimate = np.zeros((len(ix),5), 'f')
    # Growing support is driven by the distance to information, not a
    # highlight detector. Accumulating inverse-scale weights favors the rim.
    scale = 1
    while min(data.shape[:2]) > 1:
        data = cv2.pyrDown(data)
        scale *= 2
        # Bilinear interpolation at the original centres (pyrDown keeps 0).
        x,y0 = ix/scale, iy/scale
        u,v = x.astype(int),y0.astype(int)
        for dy,wy in ((0,1-(y0-v)), (1,y0-v)):
            for dx,wx in ((0,1-(x-u)), (1,x-u)):
                estimate += data[np.minimum(v+dy,len(data)-1),
                                 np.minimum(u+dx,data.shape[1]-1)]*((wx*wy/scale**2)[:,None])
    estimate /= np.maximum(estimate[:,4:],1.e-20)
    mu = estimate[:,:3]
    variance = np.maximum(0., estimate[:,3] - (mu*mu).sum(1))
    return mu, variance


def _censored(y, mu, variance, hit):
    """Minimize observed squared error plus one-sided errors for censored
    samples and expected colour uncertainty. The scalar objective is convex.
    With no evidence use the measured lower limit, never a colour preset.
    """
    lo = np.zeros(len(y), 'f')
    # Keep the radiance finite for a missing or effectively zero channel.
    # Treat the uncertainty in a saturation reading as a lower bound on
    # colour error. The minimizer cannot exceed ||y|| / sqrt(variance).
    variance = np.maximum(variance, (1.-WHITE)**2)
    hi = np.linalg.norm(y,axis=1)/np.sqrt(variance)
    for _ in range(22):
        a = .5*(lo+hi)
        r = a[:,None]*mu-y
        grad = (np.where(hit, np.minimum(0,r), r)*mu).sum(1)+a*variance
        lo = np.where(grad<0, a, lo)
        hi = np.where(grad<0, hi, a)
    return np.where(hit,np.maximum(y,hi[:,None]*mu),y)


def lift(linear, stats=None):
    # Work on the native sensor grid before resampling. Only the censored
    # channel(s) may change. Zero or conflicting support increases uncertainty.
    peak = linear.max(2)
    hit = peak >= WHITE
    if not np.any(hit) or np.all(hit):
        return linear
    mu, variance = _moments(linear,peak,hit)
    y = linear[hit]
    out = linear.copy()
    restored = _censored(y,mu,variance,y>=WHITE)
    out[hit] = restored
    if stats is not None:
        stats.recovered_pixels = int(np.any(restored > y + 1.e-5,1).sum())
    return out


def camera_range(x):
    """Above sensor white use a common scale to preserve channel ratios."""
    return np.maximum(x, 0.) / np.maximum(1., x.max(2, keepdims=True))
