"""Pilot-residual-driven defensive mixture for the frozen validation law.
Each final draw uses an independently scrambled Sobol block, with exactly
the actual allocated mixture weights in the density ratio.
"""
import numpy as np
from scipy.special import logsumexp
from scipy.linalg import solve_triangular
from scipy.optimize import minimize
from models import states,sobol_normal
from sampling5 import direction,conditional_parameters

# The last component is the Stage 5 transported Gaussian used strictly
# as a proposal (density corrected), not a change of target norm.
COMPONENTS=(('base',0.,0.),('layer',.0005,0.),('layer',.005,0.),
            ('layer',.05,0.),('layer',.5,0.),('layer',.005,1.5),
            ('layer',.05,1.5),('transport',0.,0.))
FIXED=np.array([8,3,3,3,3,2,2,8])/32.
# Actual allocations: base 1/4, transport 1/4, others 1/2.
BASE_FLOOR=.25

def logratios(P,x):
    n=len(x);v,u=direction(P);z=x@v;y=x-z[:,None]*u
    logs=[]
    for typ,s,offset in COMPONENTS:
        if typ=='base':logs.append(np.zeros(n))
        elif typ=='layer':
            center,width=conditional_parameters(P,y,u,s);center=center+offset*width
            logs.append(-np.log(width)-.5*((z-center)/width)**2+.5*z*z)
        else:
            S=.04*(np.eye(P.d)+np.ones((P.d,P.d)));T=S+P.T*P.C
            A=np.linalg.cholesky(S);B=np.linalg.cholesky(T)
            q0=solve_triangular(A,x.T,lower=True);q1=solve_triangular(B,(x-P.T*P.b).T,lower=True)
            logs.append(np.log(np.diag(A)).sum()-np.log(np.diag(B)).sum()+.5*np.sum(q0*q0-q1*q1,axis=0))
    return np.column_stack(logs)

def mixture_weight(P,x,alpha):
    alpha=np.asarray(alpha,float)
    if abs(alpha.sum()-1)>1e-12 or alpha[0]<BASE_FLOOR-1e-12 or min(alpha)<0:raise ValueError('invalid mixture')
    # Ignore exactly zero allocation without log(0) warnings.
    idx=alpha>0
    return np.exp(-logsumexp(logratios(P,x)[:,idx]+np.log(alpha[idx]),axis=1))

def allocate(alpha,blocks=32):
    """Largest remainder allocation with at least the floor in base.
    Every component draw is a disjoint complete Sobol block of power-of-two size."""
    alpha=np.asarray(alpha,float);k=np.floor(alpha*blocks).astype(int)
    k[0]=max(k[0],int(np.ceil(BASE_FLOOR*blocks)))
    while k.sum()<blocks:
        i=np.argmax(alpha*blocks-k);k[i]+=1
    while k.sum()>blocks:
        allowed=k>0;allowed[0]=k[0]>int(np.ceil(BASE_FLOOR*blocks))
        j=np.argmax(np.where(allowed,k-alpha*blocks,-np.inf));k[j]-=1
    return k

def draw(P,n,seed,alpha=FIXED,blocks=32):
    if n%blocks or (n//blocks)&(n//blocks-1):raise ValueError('block size must be power of two')
    num=allocate(alpha,blocks)
    actual=num/blocks;v,u=direction(P);S=.04*(np.eye(P.d)+np.ones((P.d,P.d)))
    F=np.linalg.cholesky(S+P.T*P.C);parts=[];j=0
    for i,(typ,s,offset) in enumerate(COMPONENTS):
        for _ in range(num[i]):
            sd=seed+1009*j+7919*i;j+=1
            x=states(P.d,n//blocks,sd)
            if typ=='layer':
                z=x@v;y=x-z[:,None]*u;center,width=conditional_parameters(P,y,u,s)
                x=y+(center+offset*width+width*z)[:,None]*u
            elif typ=='transport':
                x=P.T*P.b+sobol_normal(P.d,n//blocks,sd)@F.T
            parts.append(x)
    x=np.vstack(parts);w=mixture_weight(P,x,actual)
    return x,w,actual

def adapt(P,x,pilot_weights,F,prior=FIXED,reg=.002):
    """Convex empirical second-moment fit. F is the nonnegative integrated
    squared pilot residual + maturity mismatch², fixed before pilot assessment.
    Fit does not see option price or Greek references."""
    logr=logratios(P,x)
    # Scale per row to avoid exponential overflow, objective remains exact.
    mx=np.max(logr,axis=1);R=np.exp(logr-mx[:,None])
    ff=np.asarray(F)/max(float(np.max(F)),1e-300)
    D=pilot_weights*ff**2*np.exp(-mx)
    def fun(a):
        q=np.maximum(R@a,1e-300)
        v=D/q
        return float(np.mean(v)), -np.mean((v/q)[:,None]*R,axis=0)
    base,_=fun(prior);normal=max(base,1e-300)
    def obj(a):
        f,g=fun(a);d=a-prior
        return f/normal+reg*np.sum(d*d),g/normal+2*reg*d
    bounds=[(BASE_FLOOR,1.)]+[(0.,1.)]*(len(prior)-1)
    sol=minimize(obj,prior,jac=True,bounds=bounds,method='SLSQP',
        constraints={'type':'eq','fun':lambda a:a.sum()-1,'jac':lambda a:np.ones(len(a))},
        options={'maxiter':150,'ftol':1e-11})
    a=sol.x if sol.success and np.isfinite(sol.x).all() else prior.copy()
    # actual integer allocation (never use continuous proposal weights to reweight)
    actual=allocate(a)/32.
    diag=dict(success=bool(sol.success),message=str(sol.message),iterations=int(sol.nit),
              fixed_second_moment=base,continuous_second_moment=fun(a)[0],allocated_second_moment=fun(actual)[0],
              continuous=a.tolist(),allocated=actual.tolist())
    return actual,diag
