"""First covariance-action switching lift.  Strictly a Taylor surrogate.
For factor covariance C=Ddiag+a a^T (offdiagonal a_i a_j),
D=Σ_{i<j} a_i a_j ∂_ij.
ell1=ell0+tau D ell0. Since operators commute in log coordinates,
(∂tau+L_true)ell1=−tau D²ell0. All terms computed from independent
max-product CDF via analytic derivatives through order four.
"""
import numpy as np
from scipy.special import log_ndtr
from grouped7 import factor_parts
from maxlift9 import MaxLift,quadrature

def elementary(x,k):
    out=[np.ones(x.shape[:-1])]+[np.zeros(x.shape[:-1]) for _ in range(k)]
    for i in range(x.shape[-1]):
        for j in range(min(k,i+1),0,-1):out[j]+=out[j-1]*x[...,i]
    return out

class PerturbMaxLift(MaxLift):
    def __init__(self,P,x,order=40):
        super().__init__(P,x,order);self.a,_=factor_parts(P)
        if not np.allclose(self.Coff,np.outer(self.a,self.a)-np.diag(self.a**2),rtol=1e-12,atol=1e-14):
            raise ValueError('exact rank-one off-diagonal covariance required')
    def _one(self,t,asset=None,need_res=True):
        if asset is not None:raise ValueError('use greeks() for full perturbed lift')
        P=self.P;x=self.x
        if t==0:return P.payoff(x),np.zeros(len(x))
        h=np.sqrt(t)*P.vol;mu=x+t*P.b;z,w=quadrature(self.order);k=np.log(P.strike)
        lo=np.maximum(k,np.max(mu-12*h,axis=1));hi=np.maximum(lo,np.max(mu+12*h,axis=1))
        result=np.zeros(len(x));res=result.copy()
        for st in range(0,len(x),256):
            sl=slice(st,st+256);m=mu[sl];l=lo[sl];u=hi[sl]
            y=l[:,None]+(u-l)[:,None]*(z[None,:]+1)/2
            q=(y[:,:,None]-m[:,None,:])/h;lcdf=log_ndtr(q);lp=lcdf.sum(-1)
            wt=(u-l)[:,None]/2*w[None,:]*np.exp(y-P.r*t)
            base=np.exp(-P.r*t)*(np.exp(l)-P.strike)+np.sum(wt*(-np.expm1(lp)),axis=1)
            lm=-.5*q*q-.5*np.log(2*np.pi)-np.log(h)-lcdf
            # P^(1/4) times first derivative magnitude; e2 scales P^1/2.
            a=self.a*np.exp(lm+.25*lp[:,:,None]);E=elementary(a,4)
            D1=-np.sum(wt*(E[2]*np.exp(.5*lp)),1)
            result[sl]=base+t*D1
            if need_res:
                # P^(1/2) times second derivative, including covariance
                # factor squared; ν can have either sign.
                v=-self.a**2*q/h*np.exp(lm+.5*lp[:,:,None])
                pair=elementary(v,2)[2];over=2*np.sum(v*(E[2][...,None]-a*(E[1][...,None]-a)),axis=-1)
                cross=pair+over+6*E[4]
                res[sl]=t*np.sum(wt*cross,1)  # −tau D² ell0
        return result,res
    def greeks(self,t,asset):
        # Fourth-order centered differences of the analytic perturbed lift.
        # No differentiation of true prices. Fine step for small maturity.
        X=self.x;S=np.exp(X[:,asset,None]);e=np.zeros(self.P.d);eps=2e-5;e[asset]=eps
        def val(a):return PerturbMaxLift(self.P,X+a*e,self.order).values(t)
        b=val(0);a=val(1);m=val(-1);ap=val(2);mm=val(-2)
        dx=(-ap+8*a-8*m+mm)/(12*eps);dxx=(-ap+16*a-30*b+16*m-mm)/(12*eps**2)
        return np.stack((dx/S,(dxx-dx)/S**2),axis=-1)
