"""Support queries on censored sensor measurements, then safe output projection.

The objective is in target *linear* radiance. No common latent reconstruction
across hypotheses is assumed. See docs/inference.md for the precise scope.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
from scipy.linalg import lstsq


@dataclass
class Result:
    image: np.ndarray
    gain: float       # lower bound on decrease in weighted sum of squared errors
    upper: float      # attainable improvement cannot exceed this, up to FP tolerance
    ambiguity: float  # half largest separation of sampled feasible targets
    steps: int
    active: int
    status: str


class Uncertain(Exception):
    pass


def _lp(c, g, h):
    return linprog(c, A_ub=g, b_ub=h, method='highs',
                   options={'primal_feasibility_tolerance':1e-8,
                            'dual_feasibility_tolerance':1e-8})


class SensorSet:
    """Solutions x >= 0 of low <= A x <= high. Infinite endpoints are OK.
    Include background, binning and CFA selection in A before construction.
    Optionally impose separate, physical upper bounds by appending identity rows.
    """
    def __init__(self, A, T, low, high, name='', A_max=None):
        A=np.asarray(A,np.float64)
        T=np.asarray(T,np.float64)
        lo=np.broadcast_to(low,(len(A),)).astype(np.float64)
        hi=np.broadcast_to(high,lo.shape).astype(np.float64)
        if (A.ndim!=2 or T.ndim!=2 or A.shape[1]!=T.shape[1] or
            not np.isfinite(A).all() or not np.isfinite(T).all()
            or np.min(A)<0 or np.isnan(lo).any() or np.isnan(hi).any()
            or (lo>hi).any() or np.any(hi<0) or np.any(np.isposinf(lo))):
            raise ValueError('invalid observation operator or bounds')
        B=A if A_max is None else np.asarray(A_max,np.float64)
        if B.shape!=A.shape or not np.isfinite(B).all() or (A>B).any():
            raise ValueError('invalid sensing envelope')
        self.name=name
        self.T=T
        under=lo>0
        over=np.isfinite(hi)
        self.G=csr_matrix(np.vstack((-B[under], A[over])))
        self.h=np.r_[-lo[under],hi[over]]
        # Tighten rounding residuals with a redundant but data-derived box.
        # A blind column (all affected photosites saturated) has no finite cap.
        self.cap=np.min(np.divide(hi[over,None],A[over],
                            out=np.full_like(A[over],np.inf),where=A[over]>0),
                            axis=0,initial=np.inf)*(1+1.e-12)
        self.witness=None
        self._abs=abs(self.G).T

    def _lower(self, cost, multipliers):
        # For any lambda <= 0, G x <= h implies lambda G x >= lambda h.
        # Do not use the optimizer's success flag or primal cost as a certificate.
        lam=np.minimum(0.,multipliers)
        rem=cost-self.G.T@lam
        # Allow for dot / sparse transpose rounding. This is floating point
        # checking, not exact rational interval arithmetic.
        gamma=8*np.finfo(float).eps*(len(lam)+len(cost)+4)
        rem=rem-gamma*(abs(cost)+self._abs@(-lam))
        if np.any((rem<0)&~np.isfinite(self.cap)):return -np.inf
        neg=rem<0
        return float(lam@self.h-gamma*(abs(lam)@abs(self.h))
                     +(1+gamma)*(rem[neg]@self.cap[neg]))

    def feasible(self):
        if self.witness is not None:return True
        zero=np.zeros(self.T.shape[1])
        res=_lp(zero,self.G,self.h)
        if res.success:
            self.witness=self.T@res.x
            return True
        if res.status!=2:raise Uncertain('solver')
        # Check exclusion with a separate normalized Farkas witness.
        # min h^t mu, G^t mu >= 0, 0 <= mu <= 1.
        dual=linprog(self.h,A_ub=-self.G.T,b_ub=zero,bounds=(0.,1.))
        if dual.success and self._lower(zero,-dual.x)>1.e-10:return False
        raise Uncertain('infeasibility not verified')

    def support(self, direction):
        cost=self.T.T@direction
        res=_lp(cost,self.G,self.h)
        if not res.success:raise Uncertain('unbounded or solver')
        mu=res.ineqlin.marginals
        low=self._lower(cost,mu)
        if not np.isfinite(low):
            # Positive cost on an unbounded emitter still gives a one-sided
            # certificate. Make the dual slack strictly positive when possible.
            for factor in (1.-1.e-8,.99,0.):
                low=self._lower(cost,mu*factor)
                if np.isfinite(low):break
        if not np.isfinite(low):raise Uncertain('unbounded')
        if np.max(self.G@res.x-self.h,initial=0.)>2.e-7:
            raise Uncertain('primal residual')
        return low,self.T@res.x


def _closest(atoms, weights):
    """Closest point of a small convex hull to the origin. Active-set solve."""
    V=np.asarray(atoms)
    w=np.asarray(weights,float)
    active=list(np.flatnonzero(w>0))
    for _ in range(5*len(w)+12):
        y=w@V
        dots=V@y
        j=int(np.argmin(dots))
        if dots[j]>=y@y-1.e-11*max(1.,y@y) or j in active:break
        active.append(j)
        while len(active)>1:
            sub=V[active]
            D=sub[1:]-sub[0]
            z=lstsq(D.T,-sub[0],cond=1.e-10,lapack_driver='gelsy')[0]
            eq=np.r_[1.-z.sum(),z]
            if eq.min()>=-1.e-10:
                w[:]=0
                w[active]=np.maximum(eq,0)
                w/=w.sum()
                break
            cur=w[active]
            nn=eq<0.
            step=min(1.,np.min(cur[nn]/(cur[nn]-eq[nn])))
            w[active]=cur+step*(eq-cur)
            active=[j for j in active if w[j]>1.e-12]
            w[w<=1.e-12]=0
            w/=w.sum()
    return w


def project(baseline, hypotheses, weights=None, steps=12, tol=.003):
    """One decision for the whole patch, using a *shared* lens per explanation.

    Zero weights leave pixels unchanged. Inputs may be pre-windowed, but
    weights are a diagonal loss, NOT a post-blend on the result.
    """
    b=np.asarray(baseline,float)
    w=np.ones_like(b) if weights is None else np.broadcast_to(weights,b.shape)
    if not np.isfinite(b).all() or np.any(w<0) or not np.isfinite(w).all():
        raise ValueError('invalid baseline or loss weights')
    root=np.sqrt(w).ravel()
    base=b.ravel()
    def skip(reason):return Result(b,0.,np.inf,0.,0,0,reason)
    try:
        sets=[s for s in hypotheses if s.feasible()]
        if not sets:return skip('no consistent model')
        V=[root*(s.witness-base) for s in sets]
        wts=np.zeros(len(V))
        wts[np.argmin([v@v for v in V])]=1
        upper=np.inf
        best=0.
        delta=np.zeros_like(base)
        gap2=0.
        it=0
        for it in range(1,steps+1):
            wts=_closest(V,wts)
            d=wts@np.asarray(V)
            upper=min(upper,float(d@d))
            if d@d<1.e-20:break
            direction=root*d
            found=[s.support(direction) for s in sets]
            lower=min(v for v,_ in found)-direction@base
            lower-=1.e-11*(1+abs(direction)@abs(base))
            a=np.clip(lower/(d@d),0.,1.)
            gain=2*a*lower-a*a*(d@d)
            if gain>best:
                best=float(gain)
                delta=a*d
            if upper-best<=tol*upper+1.e-14:break
            candidate=min(found,key=lambda p:p[0])[1]
            V.append(root*(candidate-base))
            wts=np.r_[wts,0.]
        for j,v in enumerate(V):
            if j:
                gap2=max(gap2,float(np.max(np.sum((np.asarray(V[:j])-v)**2,axis=1))))
        new=base+np.divide(delta,root,where=root>0,out=np.zeros_like(base))
        return Result(new.reshape(b.shape),best,upper,.5*gap2**.5,it,len(sets),
                      'improved' if best>0 else 'abstain')
    except Uncertain as exc:
        return skip(str(exc))
