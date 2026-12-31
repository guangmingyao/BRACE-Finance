"""Partial-factor F4 lift: a different covariance, never the target price.

C = diag(v0)+a0 a0^T; proxy Cp = diag(diag(C)-theta*a0^2)+theta*a0 a0^T.
Finite Gauss-Hermite conditional mixture residual includes the derivative
of sqrt(t)*z*a (quadrature defect), not merely the continuum proxy mismatch.
Retain exact payoff at t=0. Threshold derivative integrals use local
12-sigma truncation; numerical quadrature means approximate derivatives.
"""
import numpy as np
from functools import lru_cache
from scipy.special import roots_hermitenorm,roots_legendre,log_ndtr
from grouped7 import factor_parts

@lru_cache(None)
def rules(factor,threshold):
    z,w=roots_hermitenorm(factor);q,v=roots_legendre(threshold)
    return z,w/np.sqrt(2*np.pi),q,v

class PartialMaxLift:
    def __init__(self,P,x,theta=.5,factors=6,order=36,defect=True,chunk=128):
        if P.case!='F4' or not 0<=theta<1:raise ValueError('F4 partial (not full) covariance required')
        a0,v=factor_parts(P)
        if not np.any(a0):raise ValueError('nontrivial one-factor target required')
        self.P=P;self.x=np.asarray(x);self.theta=float(theta);self.a0=a0;self.a=np.sqrt(theta)*a0
        self.var=np.diag(P.C)-self.a**2
        self.cp=np.diag(self.var)+np.outer(self.a,self.a)
        self.factors=1 if theta==0 else factors;self.order=order;self.defect=bool(defect);self.chunk=chunk
    def _one(self,t,assets=None,residual=True,parts=False):
        P=self.P;x=self.x;N=len(x);assets=np.asarray([] if assets is None else assets,dtype=int)
        if t==0:
            v=P.payoff(x);r=np.zeros(N)
            if len(assets):
                from shape10 import maturity_greeks
                D,G=maturity_greeks(P,x,assets);return v,r,D,G,r,r
            return v,r,None,None,r,r
        h=np.sqrt(t*self.var);mu=x+t*P.b;z,w,q,wq=rules(self.factors,self.order);K=np.log(P.strike)
        val=np.zeros(N);R=np.zeros(N);M=np.zeros(N);E=np.zeros(N)
        D=np.zeros((N,len(assets)));G=D.copy();st=np.sqrt(t)
        for i in range(0,N,self.chunk):
            sl=slice(i,i+self.chunk);m=mu[sl,None,:]+st*z[None,:,None]*self.a
            lo=np.maximum(K,np.max(m-12*h,axis=-1));hi=np.maximum(lo,np.max(m+12*h,axis=-1))
            y=lo[:,:,None]+(hi-lo)[:,:,None]*(q[None,None,:]+1)/2
            u=(y[:,:,:,None]-m[:,:,None,:])/h
            lc=log_ndtr(u);lp=lc.sum(-1)
            wt=(hi-lo)[:,:,None]/2*wq[None,None,:]*np.exp(y-P.r*t)*w[None,:,None]
            val[sl]=np.exp(-P.r*t)*((np.exp(lo)-P.strike)@w)+np.sum(wt*(-np.expm1(lp)),axis=(1,2))
            if residual or len(assets):
                lm=-.5*u*u-.5*np.log(2*np.pi)-np.log(h)-lc
                if residual:
                    # cross sum over original rank-one off-diagonal
                    # covariance; avoid explicit pair tensor.
                    a=self.a0*np.exp(lm+.5*lp[:,:,:,None])
                    cross=.5*(a.sum(-1)**2-np.sum(a*a,axis=-1))
                    mismatch=(1-self.theta)*np.sum(wt*cross,axis=(1,2))
                    M[sl]=mismatch
                    if self.theta>0:
                        g=np.exp(lm+lp[:,:,:,None])
                        shift=z[None,:,None]*(g@self.a)/(2*st)
                        diag=.5*((g*u/h)@(self.a*self.a))
                        # Exact finite-factor conditional-mixture defect
                        # relative to proxy generator (including its offdiag).
                        # H_ij = -integral product densities, hence
                        # -1/2 a^T H a = -diag + theta*cross.
                        # derivative of shift minus generator factor term:
                        # shift - diag + theta*cross.
                        de=np.sum(wt*(shift-diag+self.theta*cross),axis=(1,2))
                        E[sl]=de
                    R[sl]=M[sl]+E[sl] if self.defect else M[sl]
                if len(assets):
                    gi=np.exp(lm[:,:,:,assets]+lp[:,:,:,None])
                    dx=np.einsum('nfq,nfqa->na',wt,gi)
                    dxx=np.einsum('nfq,nfqa->na',wt,gi*u[:,:,:,assets]/h[assets])
                    S=np.exp(x[sl][:,assets]);D[sl]=dx/S;G[sl]=(dxx-dx)/S**2
        return val,R,D,G,M,E
    def fields(self,t):
        a=[self._one(float(s)) for s in np.atleast_1d(t)]
        return np.column_stack([v[0] for v in a]),np.column_stack([v[1] for v in a])
    def values(self,t):return np.column_stack([self._one(float(s),residual=False)[0] for s in np.atleast_1d(t)])
    def residual(self,t):return np.column_stack([self._one(float(s))[1] for s in np.atleast_1d(t)])
    def residual_parts(self,t):
        a=[self._one(float(s)) for s in np.atleast_1d(t)]
        return np.column_stack([v[4] for v in a]),np.column_stack([v[5] for v in a])
    def all_greeks(self,t,assets):
        a=[self._one(float(s),assets,residual=False) for s in np.atleast_1d(t)]
        return np.stack([v[2] for v in a],axis=-1),np.stack([v[3] for v in a],axis=-1)
    def greeks(self,t,asset):
        D,G=self.all_greeks(t,[asset]);return np.stack((D[:,0],G[:,0]),axis=-1)
