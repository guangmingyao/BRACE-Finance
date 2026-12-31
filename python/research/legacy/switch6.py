"""Independent auxiliary switching bank: reduced-correlation factor diffusion.
Never evaluates the true model's price, and uses the full original generator
for all L columns. Fixed quadrature nodes make analytic spatial derivatives exact.
"""
import numpy as np
from scipy.special import roots_legendre,roots_hermitenorm,log_ndtr
from switch_basis import BANDS

SCALES6=(.0005,.002,.008,.032,.128,.5,1.)
def switch_enrichment(P,x,order=48,nfactor=10,chunk=64,fraction=.8):
    if P.case!='F4':raise ValueError('F4 only')
    if not (0<fraction<1):raise ValueError('strict surrogate fraction')
    if P.correlation=='equicorrelation':
        a=np.sqrt(fraction*.35)*P.vol
    else:
        vals,vec=np.linalg.eigh(P.C)
        a=np.sqrt(vals[-1])*vec[:,-1]
        a*=np.sqrt(fraction*min(1,np.min(np.diag(P.C)/np.maximum(a*a,1e-300))))
    h2=np.diag(P.C)-a*a
    z,w=roots_legendre(order);k=np.log(P.strike)
    y=np.concatenate([k+(z+1)*(hi-lo)/2+lo for lo,hi in zip(BANDS[:-1],BANDS[1:])])
    wt=np.concatenate([w*(hi-lo)/2 for lo,hi in zip(BANDS[:-1],BANDS[1:])])*np.exp(y)
    zf,wf=roots_hermitenorm(nfactor);wf=wf/np.sqrt(2*np.pi)
    n=len(x);V=np.zeros((n,len(SCALES6)));L=V.copy()
    for i,s in enumerate(SCALES6):
        h=np.sqrt(s*h2)
        for st in range(0,n,chunk):
            xx=x[st:st+chunk]
            for f,wf0 in zip(zf,wf):
                t=(y[None,:,None]-xx[:,None,:]-s*P.b-np.sqrt(s)*f*a)/h
                c=log_ndtr(t);logprod=c.sum(-1);prod=np.exp(logprod)
                surv=-np.expm1(logprod)
                lam=np.exp(-.5*t*t-.5*np.log(2*np.pi)-c);ell=-lam/h
                ell2=-lam*(t+lam)/(h*h)
                ap=prod*((ell@P.b)+.5*np.sum((ell@P.C)*ell+ell2*np.diag(P.C),axis=-1))
                V[st:st+len(xx),i]+=wf0*(surv@wt)
                L[st:st+len(xx),i]+=wf0*((P.r*surv+ap)@wt)
    return V,L,[f'reduced-factor({fraction},{s})' for s in SCALES6]
