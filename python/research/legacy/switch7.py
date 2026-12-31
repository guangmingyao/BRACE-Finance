"""Compact maximum-option working dictionary and factor-aware generator.
Auxiliary covariance remains a strict surrogate, never true reference.
"""
import numpy as np
from scipy.special import roots_legendre,roots_hermitenorm,log_ndtr
from switch6 import SCALES6
from switch_basis import BANDS
from payoff_probe import payoff_bank
from grouped7 import factor_parts

def fast_switch(P,x,order=32,nfactor=8,fraction=.8,chunk=64,scales=SCALES6):
    if P.case!='F4' or not 0<fraction<1:raise ValueError('F4 strict surrogate only')
    try:
        full_a,full_v=factor_parts(P)
        a=np.sqrt(fraction)*full_a
        structured=True
    except ValueError:
        vals,vec=np.linalg.eigh(P.C)
        a=np.sqrt(vals[-1])*vec[:,-1]
        a*=np.sqrt(fraction*min(1,np.min(np.diag(P.C)/np.maximum(a*a,1e-300))))
        structured=False
    h2=np.diag(P.C)-a*a
    z,w=roots_legendre(order);k=np.log(P.strike)
    y=np.concatenate([k+(z+1)*(hi-lo)/2+lo for lo,hi in zip(BANDS[:-1],BANDS[1:])])
    wt=np.concatenate([w*(hi-lo)/2 for lo,hi in zip(BANDS[:-1],BANDS[1:])])*np.exp(y)
    zf,wf=roots_hermitenorm(nfactor);wf=wf/np.sqrt(2*np.pi)
    if not np.any(a):zf=np.array([0.]);wf=np.array([1.])
    n=len(x);V=np.zeros((n,len(scales)));L=V.copy()
    for i,s in enumerate(scales):
        h=np.sqrt(s*h2)
        for st in range(0,n,chunk):
            xx=x[st:st+chunk]
            for f,wf0 in zip(zf,wf):
                t=(y[None,:,None]-xx[:,None,:]-s*P.b-np.sqrt(s)*f*a)/h
                c=log_ndtr(t);logprod=c.sum(-1);prod=np.exp(logprod);surv=-np.expm1(logprod)
                lam=np.exp(-.5*t*t-.5*np.log(2*np.pi)-c);ell=-lam/h
                ell2=-lam*(t+lam)/(h*h)
                if structured:
                    quad=(ell@full_a)**2+(ell*ell)@full_v
                else:quad=np.sum((ell@P.C)*ell,axis=-1)
                ap=prod*(ell@P.b+.5*(quad+ell2@np.diag(P.C)))
                V[st:st+len(xx),i]+=wf0*(surv@wt)
                L[st:st+len(xx),i]+=wf0*((P.r*surv+ap)@wt)
    return V,L,[f'fast-factor({fraction},{s},{order},{nfactor})' for s in scales]

def compact_max_bank(P,x,order=32,nfactor=8):
    V,L=payoff_bank(P,x)
    A,B,k=fast_switch(P,x,order,nfactor)
    return np.column_stack((V,A)),np.column_stack((L,B)),[f'payoff-{i}' for i in range(V.shape[1])]+k

def dual_max_bank(P,x,order=32,nfactor=8):
    """Two strictly reduced-correlation surrogates. The PDE determines a
    combination; adding the second family allows covariance sensitivity
    to be represented without ever using the true-covariance price."""
    V,L=payoff_bank(P,x)
    A,B,k=fast_switch(P,x,order,nfactor,fraction=.8)
    C,D,j=fast_switch(P,x,max(24,order-8),max(6,nfactor-2),fraction=.4)
    return np.column_stack((V,A,C)),np.column_stack((L,B,D)),[f'payoff-{i}' for i in range(V.shape[1])]+k+j
