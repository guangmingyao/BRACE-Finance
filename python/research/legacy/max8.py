"""F4 direct benchmark with factor-conditional threshold interval.
For each factor node the near-one survival segment is integrated analytically.
This uses no learned basis or PDE prediction.
"""
import numpy as np
from scipy.special import roots_hermitenorm,roots_legendre,log_ndtr
from grouped7 import factor_parts

def maximum_local_quadrature(P,x,t,nz=16,ny=64):
    if P.case!='F4' or P.correlation not in ('equicorrelation','independent','signed'):raise ValueError('factor maximum required')
    if t==0:return P.payoff(x)
    a,var=factor_parts(P);h=np.sqrt(t*var);g,w=roots_hermitenorm(nz);w=w/np.sqrt(2*np.pi)
    z,q=roots_legendre(ny);K=np.log(P.strike);out=[]
    for st in range(0,len(x),8):
        m=x[st:st+8,None,:]+t*P.b+np.sqrt(t)*g[None,:,None]*a
        # For y <= max_i(m_i-12h_i), at least one conditional asset
        # exceeds y with probability >=Phi(12). Tail > 12h truncated.
        lo=np.maximum(K,np.max(m-12*h,axis=-1));hi=np.maximum(lo,np.max(m+12*h,axis=-1))
        y=lo[:,:,None]+(hi-lo)[:,:,None]*(z[None,None,:]+1)/2
        surv=-np.expm1(log_ndtr((y[:,:,:,None]-m[:,:,None,:])/h).sum(-1))
        v=np.exp(lo)-P.strike+np.sum(np.exp(y)*surv*q[None,None,:],axis=2)*(hi-lo)/2
        out.append(np.exp(-P.r*t)*(v@w))
    return np.concatenate(out)
