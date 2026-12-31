"""Independent risk-neutral reference prices, never passed to the PDE fit."""
import numpy as np
from scipy.special import ndtr
from scipy.special import roots_hermitenorm, roots_legendre
from models import sobol_normal

def geometric_call(P,x,t):
    x=np.asarray(x); t=float(t)
    a=x@P.w
    if t==0: return np.maximum(np.exp(a)-P.strike,0.)
    m=a+t*(P.w@P.b)
    v=t*(P.w@P.C@P.w)
    s=np.sqrt(v)
    d2=(m-np.log(P.strike))/s
    return np.exp(-P.r*t)*(np.exp(m+.5*v)*ndtr(d2+s)-P.strike*ndtr(d2))

def rqmc(P,x,t,n=4096,reps=8,seed=90001):
    """Independent scrambled Sobol means; fixed control coefficients, no look-ahead.
    Returns mean, pointwise standard error and individual replicate estimates.
    Replicates reuse paths across states; SE not a simultaneous confidence bound.
    """
    x=np.asarray(x)
    if t==0: return P.payoff(x),np.zeros(len(x)),np.tile(P.payoff(x),(reps,1))
    if reps<2: raise ValueError('at least two independent scrambles required')
    factor=P.gaussian_factor()
    disc=np.exp(-P.r*t)
    control=None
    if P.case=='F3': control=geometric_call(P,x,t)
    if P.case=='F5': control=np.exp(x-t*P.div)@P.signed_w
    est=[]
    for j in range(reps):
        z=sobol_normal(P.d,n,seed+j)
        step=t*P.b+np.sqrt(t)*(z@factor.T)
        chunks=[]
        for a in range(0,len(x),16):
            y=x[a:a+16,None,:]+step[None,:,:]
            f=disc*P.payoff(y)
            if P.case=='F3':
                g=disc*np.maximum(np.exp(y@P.w)-P.strike,0.)
                f=f-g+control[a:a+16,None]
            if P.case=='F5':
                g=disc*(np.exp(y)@P.signed_w)
                f=f-.5*(g-control[a:a+16,None])
            chunks.append(f.mean(axis=1))
        est.append(np.concatenate(chunks))
    est=np.array(est)
    return est.mean(axis=0),est.std(axis=0,ddof=1)/np.sqrt(reps),est

def maximum_quadrature(P,x,t,nz=48,ny=128):
    """Independent conditional normal quadrature for F4 and nonnegative
    equicorrelation/independence. The common factor is integrated by
    Gauss-Hermite, the log-price survival integral by Gauss-Legendre.
    No fitted trial functions or PDE recovery are used.
    """
    if P.case!='F4' or P.correlation not in ('equicorrelation','independent'):
        raise ValueError('conditional quadrature not available for this model')
    if t==0: return P.payoff(x)
    rho=.35 if P.correlation=='equicorrelation' else 0.
    z,wz=roots_hermitenorm(nz);wz=wz/np.sqrt(2*np.pi)
    y,wy=roots_legendre(ny)
    mean=np.asarray(x)+t*P.b
    # Upper tail truncated at 12 marginal standard deviations above
    # the largest relevant mean or the strike (whichever is greater).
    upper=np.maximum(mean.max(axis=1)+12*np.sqrt(t)*P.vol.max(),np.log(P.strike)+12*np.sqrt(t)*P.vol.max())
    lo=np.log(P.strike); result=np.empty(len(x))
    a=np.sqrt(t*rho)*P.vol; b=np.sqrt(t*(1-rho))*P.vol
    for st in range(0,len(x),8):
        m=mean[st:st+8]; up=upper[st:st+8]
        s=lo+(y[None,:]+1)*(up[:,None]-lo)/2
        # Integrate conditional survival = 1 - P(all assets <= threshold).
        c=(s[:,None,:,None]-m[:,None,None,:]-z[None,:,None,None]*a)/b
        from scipy.special import log_ndtr
        surv=-np.expm1(log_ndtr(c).sum(axis=-1))
        result[st:st+8]=np.exp(-P.r*t)*(surv*wz[None,:,None]*np.exp(s[:,None,:])*wy[None,None,:]).sum(axis=(1,2))*(up-lo)/2
    return result

def reference_grid(P,x,times,n,reps,seed):
    """Y, pointwise estimated uncertainty, metadata. F4 uses conditional
    quadrature where available with a doubled-order difference diagnostic."""
    ys=[];es=[]; kinds=[]
    for t in times:
        if t==0:
            y=P.payoff(x); e=np.zeros(len(x));kind='exact payoff'
        elif P.case in ('F1','F2'):
            y=geometric_call(P,x,t);e=np.zeros(len(x));kind='analytic'
        elif P.case=='F4' and P.correlation in ('equicorrelation','independent'):
            y=maximum_quadrature(P,x,t,48,128)
            fine=maximum_quadrature(P,x,t,96,256)
            e=np.abs(y-fine);y=fine;kind='conditional quadrature (order-difference)'
        else:
            y,e,_=rqmc(P,x,t,n,reps,seed);kind='RQMC standard error'
        ys.append(y);es.append(e);kinds.append(kind)
    return np.column_stack(ys),np.column_stack(es),'; '.join(sorted(set(kinds)))
