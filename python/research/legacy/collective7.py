"""Collective conditional RQMC for the fixed weighted-basket European models.
Exact Gaussian decomposition along a sign-aligned common loading; analytic
positive-part expectation of A+ exp(h Z)-A- exp(-h Z)-K.
Independent from all BRACE basis functions and space-time recovery.
"""
import numpy as np
from scipy.special import ndtr
from models import sobol_normal
from references import geometric_call

def direction(P):
    if P.case not in ('F3','F5'):raise ValueError('weighted basket only')
    w=P.w if P.case=='F3' else P.signed_w
    u=np.sign(w);k=1/np.sqrt(u@np.linalg.solve(P.C,u))
    a=k*u;R=P.C-np.outer(a,a)
    lam,Q=np.linalg.eigh(R)
    if lam[0]<-1e-12*lam[-1]:raise ValueError('conditional covariance not PSD')
    # rank d-1 exactly, smallest eigenmode is the integrated scalar.
    keep=np.arange(P.d-1,0,-1)
    return k,Q[:,keep]*np.sqrt(np.maximum(lam[keep],0.))

def conditional_collective(P,x,t,paths=4096,reps=8,seed=977001,asset=None):
    """Value (or Delta/Gamma for specified asset), pointwise standard error.
    Every state evaluated using exactly shared residual Gaussian samples.
    No calibration or fitting to reference labels.
    """
    if t==0:
        if asset is not None:raise ValueError('Greeks at kink not defined')
        return P.payoff(x),np.zeros(len(x))
    k,F=direction(P);h=k*np.sqrt(t);w=P.w if P.case=='F3' else P.signed_w
    pos=w>0;neg=w<0;S=np.exp(x);disc=np.exp(-P.r*t);eh=np.exp(.5*h*h)
    control=S@(w*np.exp(-P.div*t))
    out=[]
    for rep in range(reps):
        q=sobol_normal(P.d-1,paths,seed+rep)
        E=np.exp(t*P.b+np.sqrt(t)*(q@F.T))
        plus=(S[:,pos]*w[pos])@E[:,pos].T
        if P.case=='F3':
            minus=0.;z0=np.log(P.strike/plus)/h
        else:
            minus=(S[:,neg]*(-w[neg]))@E[:,neg].T
            z0=(.5*np.log(minus/plus)+np.arcsinh(P.strike/(2*np.sqrt(plus*minus))))/h
        pp=ndtr(h-z0);pm=ndtr(-h-z0);p0=ndtr(-z0)
        if asset is None:
            val=disc*(eh*(plus*pp-minus*pm)-P.strike*p0)
            # Exact expected linear basket, fixed half coefficient as in Stage 6.
            val-=.5*(disc*eh*(plus-minus)-control[:,None])
            out.append(val.mean(1))
        else:
            i=asset;sign=np.sign(w[i])
            # Conditional first log-price derivative. The strike-root boundary
            # term vanishes because the payoff is zero there.
            ai=S[:,i,None]*abs(w[i])*E[:,i][None,:]
            d=sign*ai*eh*(pp if sign>0 else pm)
            # derivative of z0 from the implicit positive-part boundary;
            # write the root slope as h*sqrt(K^2+4 A+ A-) to avoid overflow.
            slope=h*np.sqrt(P.strike**2+4*plus*minus)
            dz=-sign*ai*np.exp(sign*h*z0)/slope
            den=np.exp(-.5*(sign*h-z0)**2)/np.sqrt(2*np.pi)
            gam=-sign*ai*eh*den*dz
            delta=disc*d/S[:,i,None]
            delta-=.5*(disc*sign*ai*eh/S[:,i,None]-w[i]*np.exp(-P.div[i]*t))
            out.append(np.column_stack((delta.mean(1),(disc*gam/S[:,i,None]**2).mean(1))))
    out=np.asarray(out)
    return out.mean(0),out.std(0,ddof=1)/np.sqrt(reps)
