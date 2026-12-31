"""Known model-based European price bounds, without price references.
Jensen / single-asset lower bounds and linear upper bounds.
For F4 use the largest individual Black-Scholes call as a valid stronger
lower bound, not an approximation of the max-option reference.
"""
import numpy as np
from scipy.special import ndtr

def bounds(P,x,t,strong_max=True):
    t=np.atleast_1d(t)[None,:];x=np.asarray(x);disc=np.exp(-P.r*t)
    if P.case in ('F1','F2'):
        v=P.w@P.C@P.w
        u=np.exp((x@P.w)[:,None]+t*(P.w@P.b+.5*v))*disc
        lo=np.maximum(u-P.strike*disc,0);hi=u
    else:
        u=np.exp(x[:,:,None]-P.div[None,:,None]*t[None,:,:])
        if P.case=='F4':
            hi=u.sum(1);lo=np.maximum(u.max(1)-P.strike*disc,0)
            if strong_max:
                # Marginal calls, exact on each one-asset marginal.
                s=np.sqrt(t)[None,:,:]*P.vol[None,:,None]
                m=x[:,:,None]+t[None,:,:]*P.b[None,:,None]
                z=(m-np.log(P.strike))/np.maximum(s,1e-300)
                call=u*ndtr(z+s)-P.strike*disc*ndtr(z)
                lo=np.maximum(lo,call.max(1))
        else:
            w=P.w if P.case=='F3' else P.signed_w
            lo=np.maximum(np.einsum('nid,i->nd',u,w)-P.strike*disc,0)
            hi=np.einsum('nid,i->nd',u,np.maximum(w,0))
    return lo,hi

def metrics(P,x,t,pred,tol=1e-10):
    lo,hi=bounds(P,x,t);badlo=np.maximum(lo-pred,0);badhi=np.maximum(pred-hi,0)
    # Count positive-time violations only; exact maturity separately.
    i=np.flatnonzero(np.asarray(t)>0);badlo=badlo[:,i];badhi=badhi[:,i]
    return dict(lower_fraction=float(np.mean(badlo>tol)),upper_fraction=float(np.mean(badhi>tol)),
                lower_rms=float(np.sqrt(np.mean(badlo**2))),upper_rms=float(np.sqrt(np.mean(badhi**2))),
                lower_max=float(badlo.max(initial=0)),upper_max=float(badhi.max(initial=0)),
                negative_fraction_1e8=float(np.mean(pred[:,i]<-1e-8)),
                negative_rms=float(np.sqrt(np.mean(np.minimum(pred[:,i],0)**2))))
