"""Switch-aware surrogate lift for the F4 max call.
Use the exact Gaussian lognormal maximum with diagonal covariance only.
The original off-diagonal covariance is recovered by the forced PDE,
not by using the true correlated option price.  Exact maturity trace.
Local log-threshold quadrature resolves both exercise and switching.
"""
import numpy as np
from scipy.special import roots_legendre,log_ndtr
from functools import lru_cache
from operator_basis import geometry
from lift8 import LocalLift
from paper1_core import svd_basis
from scipy import linalg as la
@lru_cache(None)
def quadrature(order):return roots_legendre(order)

class MaxLift:
    def __init__(self,P,x,order=32):
        if P.case!='F4':raise ValueError('F4 required')
        if np.max(np.abs(P.C-np.diag(np.diag(P.C))))<1e-15:
            raise ValueError('proxy would be the true independent price')
        self.P=P;self.x=np.asarray(x);self.order=order
        self.Coff=P.C-np.diag(np.diag(P.C))
        self.pairs=np.triu_indices(P.d,k=1)
    def _one(self,t,asset=None,need_res=True):
        P=self.P;x=self.x;n=len(x);k=np.log(P.strike)
        if t==0:
            if asset is not None:raise ValueError('positive time required for Greeks')
            return P.payoff(x),np.zeros(n)
        h=np.sqrt(t)*P.vol;mu=x+t*P.b;z,w=quadrature(self.order)
        lo=np.maximum(k,np.max(mu-12*h,axis=1))
        hi=np.maximum(lo,np.max(mu+12*h,axis=1))
        result=np.zeros(n);res=np.zeros(n);gam=np.zeros(n)
        for start in range(0,n,256):
            sl=slice(start,start+256);m=mu[sl];l=lo[sl];u=hi[sl]
            y=l[:,None]+(u-l)[:,None]*(z[None,:]+1)/2
            q=(y[:,:,None]-m[:,None,:])/h
            lcdf=log_ndtr(q);logprod=lcdf.sum(axis=-1)
            wt=(u-l)[:,None]/2*w[None,:]*np.exp(y-P.r*t)
            if asset is None:
                result[sl]=np.exp(-P.r*t)*(np.exp(l)-P.strike)+np.sum(wt*(-np.expm1(logprod)),axis=1)
            # Use log tails for product and Mills ratios. The logprod/2
            # factor handles underflow before the covariance contraction.
            if need_res or asset is not None:
                lm=-.5*q*q-.5*np.log(2*np.pi)-np.log(h)-lcdf
                if need_res:
                    scaled=np.exp(lm+.5*logprod[:,:,None])
                    i,j=self.pairs
                    cross=np.sum(scaled[:,:,i]*scaled[:,:,j]*self.Coff[i,j],axis=2)
                    res[sl]=np.sum(wt*cross,axis=1)
                if asset is not None:
                    g=np.exp(lm[:,:,asset]+logprod)
                    dx=np.sum(wt*g,axis=1);dxx=np.sum(wt*g*q[:,:,asset]/h[asset],axis=1)
                    S=np.exp(x[sl,asset]);result[sl]=dx/S;gam[sl]=(dxx-dx)/(S*S)
        return (result,gam) if asset is not None else (result,res)
    def fields(self,t):
        arr=[self._one(float(s)) for s in np.atleast_1d(t)]
        return tuple(np.column_stack(v) for v in zip(*arr))
    def values(self,t):
        return np.column_stack([self._one(float(s),need_res=False)[0] for s in np.atleast_1d(t)])
    def greeks(self,t,asset):
        return np.stack([np.column_stack(self._one(float(s),asset,False)) for s in np.atleast_1d(t)],axis=1)

def source_actions(V,L,w,lift,Vv,Lv,liftv,times=(.0001,.0005,.002,.01,.05,.25,1.),powers=2):
    """Shifted inverse actions driven by any specified lift residual."""
    W=svd_basis(V,L,w,V.shape[1],.03,1e-11);A=V@W;B=L@W;Av=Vv@W;Bv=Lv@W
    sw=np.sqrt(w/len(w));Ft=-lift.fields(times)[1];Fv=-liftv.fields(times)[1];cols=[];diag=[]
    for j,t in enumerate(times):
        sig=1/t;h=Ft[:,j];hv=Fv[:,j];scale=max(np.sqrt(np.mean(w*h*h)),1e-300)
        h=sig*h/scale;hv=sig*hv/scale;mat=(B+sig*A)*sw[:,None];sc=np.maximum(la.norm(mat,axis=0),1e-300)
        U,s,T=la.svd(mat/sc,full_matrices=False);keep=s>s[0]*1e-12;X=(T[keep].T/s[keep])/sc[:,None]
        for power in range(1,powers+1):
            c=X@(U[:,keep].T@(sw*h));cols.append(W@c)
            diag.append(dict(time=t,shift=sig,power=power,
                train_defect=la.norm(sw*((B+sig*A)@c-h))/max(la.norm(sw*h),1e-300),
                validation_defect=la.norm((Bv+sig*Av)@c-hv)/max(la.norm(hv),1e-300)))
            h=sig*A@c;hv=sig*Av@c
    return np.column_stack(cols),diag

class CachedSource:
    """Fit a time-interpolated *known forcing* for costly switching lift.
    Geometrically divided intervals and Chebyshev-Lobatto nodes; evaluates
    the same full generator residual (no reference). Audit interpolation
    at withheld midpoints.  For small first interval use sqrt(t) scaling
    to regularize singular switching source. No forced tau=0 collocation.
    """
    def __init__(self,lift,mesh,order=5):
        from scipy.interpolate import BarycentricInterpolator
        self.lift=lift
        # Use the same dyadic edges as Stage 8, not 4 subdivisions per edge.
        self.edges=np.unique(np.r_[2.**np.arange(-24,1),1.])
        self.interps=[];self.order=order;self.npoints=0
        for a,b in zip(self.edges[:-1],self.edges[1:]):
            z=(1-np.cos(np.pi*np.arange(order+1)/order))/2
            times=a*(b/a)**z
            values=-lift.fields(times)[1]*np.sqrt(times)[None,:]
            self.interps.append(BarycentricInterpolator(np.log(times),values,axis=1));self.npoints+=len(times)
        self.first=-lift.fields([self.edges[0]])[1][:,0]*np.sqrt(self.edges[0]);self.npoints+=1
    def __call__(self,t):
        t=np.asarray(t);v=np.empty((len(self.first),len(t)))
        for j,s in enumerate(t):
            if s<self.edges[0]:v[:,j]=-self.lift.fields([s])[1][:,0]
            else:
                k=min(len(self.interps)-1,max(0,np.searchsorted(self.edges,s,side='right')-1))
                v[:,j]=self.interps[k](np.log(s))/np.sqrt(s)
        return v
    def audit(self,t):
        exact=-self.lift.fields(t)[1];approx=self(t)
        denom=np.maximum(np.sqrt(np.mean(exact**2,axis=0)),1e-300)
        return np.sqrt(np.mean((approx-exact)**2,axis=0))/denom
