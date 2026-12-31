"""Independent analytic conditional Greeks (normalized stock/price units).
No reference evaluations enter the approximation or rank selection.
"""
import numpy as np
from scipy.special import ndtr,log_ndtr,roots_hermitenorm,roots_legendre
from models import sobol_normal
from references import geometric_call

def geometric_greeks(P,x,t,asset):
    mu=x@P.w+t*(P.w@P.b);v=t*(P.w@P.C@P.w);s=np.sqrt(v)
    d1=(mu-np.log(P.strike)+v)/s
    D=np.exp(mu+.5*v-P.r*t)*ndtr(d1)
    G=D+np.exp(mu+.5*v-P.r*t-.5*d1*d1)/np.sqrt(2*np.pi*v)
    w=P.w[asset];S=np.exp(x[:,asset])
    return np.column_stack((w*D/S,(w*w*G-w*D)/(S*S)))

def conditional_greeks(P,x,t,asset,paths=16384,reps=8,seed=741001):
    """Condition on all coordinates except asset, analytically integrate its
    call or put. Returns Delta/Gamma with independent scramble standard errors.
    Works with signed spread; positive and negative weights yield opposite Delta.
    F4 uses conditional max/strike, as a general-covariance reference."""
    if t<=0:raise ValueError('positive times only')
    if P.case in ('F1','F2'):return geometric_greeks(P,x,t,asset),np.zeros((len(x),2))
    i=asset;j=np.delete(np.arange(P.d),i)
    Cj=P.C[np.ix_(j,j)];a=np.linalg.solve(Cj,P.C[j,i])
    cv=t*(P.C[i,i]-P.C[i,j]@a);s=np.sqrt(cv)
    eig,Q=np.linalg.eigh(Cj);factor=Q[:,::-1]*np.sqrt(eig[::-1]);out=[]
    w=P.w if P.case=='F3' else P.signed_w
    for rep in range(reps):
        delta=np.sqrt(t)*(sobol_normal(len(j),paths,seed+rep)@factor.T);cond=delta@a
        vals=[]
        for st in range(0,len(x),8):
            xx=x[st:st+8];S=np.exp(xx[:,i,None]);u=np.exp(xx[:,None,j]+t*P.b[j]+delta[None,:,:])
            m=xx[:,i,None]+t*P.b[i]+cond[None,:]
            if P.case=='F4':
                K=np.maximum(P.strike,u.max(axis=2));m0=m;sign=1
            else:
                K=P.strike-u@w[j] if w[i]>0 else u@w[j]-P.strike
                m0=m+np.log(abs(w[i]));sign=1 if w[i]>0 else -1
            pos=K>0;d1=(m0-np.log(np.maximum(K,1e-300))+cv)/s;mean=np.exp(m0+.5*cv)
            D=mean*np.where(pos,ndtr(d1) if sign>0 else -ndtr(-d1),1. if sign>0 else 0.)
            G=np.where(pos,mean*np.exp(-.5*d1*d1)/np.sqrt(2*np.pi)/s,0.)
            dd=np.exp(-P.r*t)*D/S
            # Fixed control: expected derivative of signed linear basket, no Gamma term.
            if P.case=='F5':
                dd-=.5*(np.exp(-P.r*t)*sign*mean/S-w[i]*np.exp(-P.div[i]*t))
            vals.append(np.column_stack((dd.mean(1),(np.exp(-P.r*t)*G/S**2).mean(1))))
        out.append(np.vstack(vals))
    out=np.array(out)
    return out.mean(0),out.std(0,ddof=1)/np.sqrt(reps)

def max_factor_greeks(P,x,t,asset,nfactor=64,nthreshold=96):
    """Independent F4 Greek integration in the chosen asset's standardized
    threshold coordinate; adapts integration interval to its Gaussian width.
    This is NOT a basis feature or differentiation of the PDE solution."""
    from grouped7 import factor_parts
    a,v=factor_parts(P);h=np.sqrt(t*v);g,w=roots_hermitenorm(nfactor);w=w/np.sqrt(2*np.pi)
    z,q=roots_legendre(nthreshold);i=asset;j=np.delete(np.arange(P.d),i)
    Y=np.zeros((len(x),2))
    for st in range(0,len(x),8):
        xx=x[st:st+8];S=np.exp(xx[:,i]);mu=xx[:,None,:]+t*P.b+np.sqrt(t)*g[None,:,None]*a
        lo=np.minimum(12,np.maximum(-12,(np.log(P.strike)-mu[:,:,i])/h[i]))
        zz=lo[:,:,None]+(z[None,None,:]+1)*(12-lo[:,:,None])/2
        y=mu[:,:,i,None]+h[i]*zz
        logprod=log_ndtr((y[:,:,:,None]-mu[:,:,None,j])/h[j]).sum(-1)
        integrand=np.exp(logprod-.5*zz*zz-.5*np.log(2*np.pi)+y)
        weights=w[None,:,None]*q[None,None,:]*(12-lo[:,:,None])/2
        D=np.sum(integrand*weights,axis=(1,2))*np.exp(-P.r*t)
        G=np.sum(integrand*(zz/h[i]-1)*weights,axis=(1,2))*np.exp(-P.r*t)
        Y[st:st+len(xx)]=np.column_stack((D/S,G/S**2))
    return Y

def reference_greeks(P,x,t,asset,power=14,reps=8):
    if P.case=='F4' and P.correlation in ('equicorrelation','independent','signed'):
        fine=max_factor_greeks(P,x,t,asset,96,128);coarse=max_factor_greeks(P,x,t,asset,48,64)
        return fine,abs(fine-coarse)
    return conditional_greeks(P,x,t,asset,2**power,reps)
