"""Financial shape constraints and matching analytic lift derivatives.
All quantities are in normalized price/spot units, never true reference
prices. F2 convexity applies in the geometric underlying, not each spot.
"""
import numpy as np
from scipy.special import log_ndtr
from bounds9 import bounds
from maxlift9 import MaxLift,quadrature

def weights(P,assets):
    ix=np.asarray(assets)
    return P.signed_w[ix] if P.case=='F5' else np.ones(len(ix)) if P.case=='F4' else P.w[ix]
def delta_cap(P,x,t,assets):
    t=np.atleast_1d(t);ix=np.asarray(assets);w=abs(weights(P,ix))
    if P.case in ('F1','F2'):
        v=P.w@P.C@P.w;k=P.w@P.b+.5*v
        underlying=np.exp((x@P.w)[:,None]+t*(k-P.r))
        return w[None,:,None]*underlying[:,None,:]/np.exp(x[:,ix,None])
    return np.broadcast_to(w[None,:,None]*np.exp(-P.div[ix,None]*t), (len(x),len(ix),len(t)))

def spot_derivatives(x,assets,D,H):
    """D,H have shape (states, assets, columns or times)."""
    S=np.exp(x[:,np.asarray(assets),None]);return D/S,(H-D)/S**2

def convex_measure(P,x,assets,delta,gamma):
    if P.case=='F2':
        ix=np.asarray(assets)
        return gamma+(1-P.w[ix])[None,:,None]*delta/np.exp(x[:,ix,None])
    return gamma

def maturity_greeks(P,x,assets):
    """Classical derivatives at differentiable points of terminal payoff.
    Exact exercise/tie points use an arbitrary zero/subgradient convention
    for the audit only. Never used as positive-time PDE collocation."""
    ix=np.asarray(assets);s=np.exp(x[:,ix]);active=P.intrinsic(x)>0
    if P.case=='F4':
        d=(x.argmax(1)[:,None]==ix[None,:])*active[:,None];g=np.zeros_like(d,dtype=float)
    elif P.case in ('F1','F2'):
        a=np.exp(x@P.w)[:,None];d=active[:,None]*a*P.w[ix]/s;g=(P.w[ix]-1)*d/s
    else:d=active[:,None]*weights(P,ix);g=np.zeros_like(d)
    return d,g

def max_greeks_all(lift,t,assets):
    """Reuse a single fixed threshold quadrature for all selected F4
    proxy derivatives, analytically matching MaxLift.greeks."""
    P=lift.P;x=lift.x;ix=np.asarray(assets);N=len(x);t=np.asarray(t)
    D=np.zeros((N,len(ix),len(t)));G=D.copy();z,w=quadrature(lift.order);K=np.log(P.strike)
    for j,tau in enumerate(t):
        if tau==0:D[:,:,j],G[:,:,j]=maturity_greeks(P,x,ix);continue
        h=np.sqrt(tau)*P.vol;mu=x+tau*P.b
        lo=np.maximum(K,np.max(mu-12*h,axis=1));hi=np.maximum(lo,np.max(mu+12*h,axis=1))
        for st in range(0,N,128):
            sl=slice(st,st+128);m=mu[sl];l=lo[sl];u=hi[sl]
            y=l[:,None]+(u-l)[:,None]*(z[None,:]+1)/2
            q=(y[:,:,None]-m[:,None,:])/h;lc=log_ndtr(q);lp=lc.sum(-1)
            qi=q[:,:,ix];der=np.exp(lp[:,:,None]-.5*qi**2-.5*np.log(2*np.pi)-lc[:,:,ix])/h[ix]
            wt=(u-l)[:,None]/2*w[None,:]*np.exp(y-P.r*tau);dx=np.einsum('nq,nqi->ni',wt,der)
            dxx=np.einsum('nq,nqi->ni',wt,der*qi/h[ix]);S=np.exp(x[sl][:,ix])
            D[sl,:,j]=dx/S;G[sl,:,j]=(dxx-dx)/S**2
    return D,G

def lift_greeks(lift,t,assets):
    t=np.asarray(t);P=lift.P;x=lift.x;ix=np.asarray(assets)
    if isinstance(lift,MaxLift):return max_greeks_all(lift,t,ix)
    D=np.zeros((len(x),len(ix),len(t)));G=D.copy();j=np.flatnonzero(t>0)
    for k,i in enumerate(ix):
        if len(j):
            a=lift.greeks(t[j],int(i));D[:,k,j]=a[:,:,0];G[:,k,j]=a[:,:,1]
    if np.any(t==0):
        d,g=maturity_greeks(P,x,ix);D[:,:,t==0]=d[:,:,None];G[:,:,t==0]=g[:,:,None]
    return D,G

def shape_metrics(P,x,t,assets,delta,gamma,tol=1e-8):
    t=np.asarray(t);i=np.flatnonzero(t>0);cap=delta_cap(P,x,t,assets);w=weights(P,assets)
    sd=delta*np.sign(w)[None,:,None];conv=convex_measure(P,x,assets,delta,gamma)
    defs={'delta_lower':np.maximum(-sd[:,:,i],0),'delta_upper':np.maximum(sd[:,:,i]-cap[:,:,i],0),
          'convex':np.maximum(-conv[:,:,i],0)}
    row={}
    for k,v in defs.items():
        row[k+'_fraction']=float(np.mean(v>tol));row[k+'_rms']=float(np.sqrt(np.mean(v*v)));row[k+'_max']=float(v.max(initial=0))
    return row

class ConstraintData:
    """A z(t) >= b(t) for price lower and signed delta box / convexity.
    Rows scaled by natural asset weight; scale is recorded and physical
    validation metrics are computed separately. No target-price data.
    """
    def __init__(self,P,xp,Vp,liftp,xg,Dg,Hg,liftg,assets,times):
        self.times=np.unique(times);t=self.times;self.P=P;self.assets=np.asarray(assets)
        lo,hi=bounds(P,xp,t);ep=liftp.values(t) if isinstance(liftp,MaxLift) else liftp.fields(t)[0]
        self.Aprice=Vp;self.bprice=lo-ep
        D,G=spot_derivatives(xg,assets,Dg,Hg);ed,eg=lift_greeks(liftg,t,assets)
        cap=delta_cap(P,xg,t,assets);ww=weights(P,assets);scale=np.maximum(abs(ww),1e-10)[None,:,None]
        sign=np.sign(ww)[None,:,None]
        d=D*sign/scale;ed=ed*sign/scale
        c=convex_measure(P,xg,assets,D,G)/scale;ec=convex_measure(P,xg,assets,ed*scale*sign,eg)/scale
        r=Vp.shape[1]
        self.A=np.vstack((Vp,d.reshape(-1,r),-d.reshape(-1,r),c.reshape(-1,r)))
        self.b=np.vstack((self.bprice,(-ed).reshape(-1,len(t)),(ed-cap/scale).reshape(-1,len(t)),(-ec).reshape(-1,len(t))))
        m=len(xg)*len(assets);self.groups=np.r_[np.zeros(len(xp),int),np.ones(m,int),np.full(m,2,int),np.full(m,3,int)]
    def lookup(self,t):
        # Floating point addition on separately generated time nodes can
        # differ by one ulp; use a nearest-index check.
        t=np.asarray(t);i=np.searchsorted(self.times,t);i=np.clip(i,0,len(self.times)-1);prev=np.maximum(0,i-1)
        i=np.where(abs(self.times[prev]-t)<abs(self.times[i]-t),prev,i)
        if np.max(abs(self.times[i]-t),initial=0)>1e-13:raise ValueError('missing cached time')
        return i
    def rhs(self,t):return self.b[:,self.lookup(t)]
