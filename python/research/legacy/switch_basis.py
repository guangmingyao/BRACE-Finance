"""Exploratory maximum-option switching directions, from an auxiliary
DIAGONAL generator. NOT the actual correlated price reference.

Each smooth band is a finite, fixed Gauss quadrature of the survival
of a maximum under a diagonal lognormal diffusion at an auxiliary
scale. Its differential action uses the FULL original covariance.
This provides smooth functions sensitive to every possible winner.
"""
import numpy as np
from scipy.special import roots_legendre,log_ndtr
from operator_basis import operator_bank
SCALES=(.001,.004,.016,.064,.25,1.)
BANDS=(0.,.15,.35,.65,1.1,2.5)
ORDER=80

def switch_bank(P,x,order=ORDER,chunk=64):
    if P.case!='F4':raise ValueError('F4 only')
    z,w=roots_legendre(order);k=np.log(P.strike)
    a=np.concatenate([k+(z+1)*(hi-lo)/2+lo for lo,hi in zip(BANDS[:-1],BANDS[1:])])
    wt=np.concatenate([w*(hi-lo)/2 for lo,hi in zip(BANDS[:-1],BANDS[1:])])*np.exp(a)
    n,d=x.shape; nb=len(BANDS)-1
    V=np.empty((n,len(SCALES)*nb));L=V.copy()
    for i,s in enumerate(SCALES):
        h=P.vol*np.sqrt(s)
        for st in range(0,n,chunk):
            y=x[st:st+chunk];t=(a[None,:,None]-y[:,None,:]-s*P.b)/h
            c=log_ndtr(t); logprod=c.sum(-1); prod=np.exp(logprod)
            surv=-np.expm1(logprod)
            lam=np.exp(-.5*t*t-.5*np.log(2*np.pi)-c)
            ell=-lam/h
            ell2=-lam*(t+lam)/(h*h)
            # A product probability, using the full covariance, including correlations.
            a_prod=prod*((ell@P.b)+.5*np.sum((ell@P.C)*ell+ell2*np.diag(P.C),axis=-1))
            value=np.sum((surv*wt).reshape(len(y),nb,order),axis=-1)
            act=np.sum(((P.r*surv+a_prod)*wt).reshape(len(y),nb,order),axis=-1)
            V[st:st+len(y),i*nb:(i+1)*nb]=value
            L[st:st+len(y),i*nb:(i+1)*nb]=act
    return V,L,[f'diag-band(s={s},j={j})' for s in SCALES for j in range(nb)]

def switching_union(P,x,base='payoff'):
    V,L,k=operator_bank(P,x,base)
    A,B,j=switch_bank(P,x)
    return np.column_stack((V,A)),np.column_stack((L,B)),k+j


def switching_total(P,x,base='payoff'):
    V,L,k=operator_bank(P,x,base)
    A,B,_=switch_bank(P,x)
    # Keep complete auxiliary payoffs, not tiny separate tail-band
    # columns. Prevent normalizing essentially zero tail directions.
    A=A.reshape(len(x),len(SCALES),len(BANDS)-1).sum(axis=2)
    B=B.reshape(len(x),len(SCALES),len(BANDS)-1).sum(axis=2)
    return np.column_stack((V,A)),np.column_stack((L,B)),k+[f'diag-full(s={s})' for s in SCALES]

def factor_bank(P,x,order=48,nfactor=12,chunk=32):
    """Single-factor covariance surrogate, fixed half leading spectral
    component + diagonal. Full covariance appears in L, not in surrogate
    expectation. Complete auxiliary payoffs avoid tail-band equilibration.
    """
    from scipy.special import roots_hermitenorm
    vals,vec=np.linalg.eigh(P.C)
    a=np.sqrt(.5*vals[-1])*vec[:,-1]
    h2=np.diag(P.C)-a*a
    if np.min(h2)<=0:raise ValueError('surrogate must be positive definite')
    z,w=roots_legendre(order);k=np.log(P.strike)
    y=np.concatenate([k+(z+1)*(hi-lo)/2+lo for lo,hi in zip(BANDS[:-1],BANDS[1:])])
    wt=np.concatenate([w*(hi-lo)/2 for lo,hi in zip(BANDS[:-1],BANDS[1:])])*np.exp(y)
    zf,wf=roots_hermitenorm(nfactor);wf=wf/np.sqrt(2*np.pi)
    n=len(x);V=np.zeros((n,len(SCALES)));L=V.copy()
    for i,s in enumerate(SCALES):
        h=np.sqrt(s*h2)
        for st in range(0,n,chunk):
            xx=x[st:st+chunk]
            for f,wf0 in zip(zf,wf):
                t=(y[None,:,None]-xx[:,None,:]-s*P.b-np.sqrt(s)*f*a)/h
                c=log_ndtr(t);logprod=c.sum(-1);prod=np.exp(logprod)
                surv=-np.expm1(logprod)
                lam=np.exp(-.5*t*t-.5*np.log(2*np.pi)-c);ell=-lam/h;ell2=-lam*(t+lam)/(h*h)
                ap=prod*((ell@P.b)+.5*np.sum((ell@P.C)*ell+ell2*np.diag(P.C),axis=-1))
                V[st:st+len(xx),i]+=wf0*(surv@wt)
                L[st:st+len(xx),i]+=wf0*((P.r*surv+ap)@wt)
    return V,L,[f'factor-full(s={s})' for s in SCALES]

def switching_factor(P,x):
    V,L,k=switching_total(P,x)
    A,B,j=factor_bank(P,x)
    return np.column_stack((V,A)),np.column_stack((L,B)),k+j
