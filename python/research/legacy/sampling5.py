"""Density-corrected payoff-interface sampling, with the frozen target law.

x=y+u*z, z=v'x/sqrt(v'Sigma v), y independent of z under mu.
Replace N(0,1) conditional law of z by a mixture centered at the exact
strike root for y+s*b, with width from the local normal diffusion.
All proposal densities are computed relative to mu; weights are mu/q.
"""
import numpy as np
from scipy.special import logsumexp
from models import states,sobol_normal

SCALES=np.array([.0005,.005,.05,.5])
FLOOR=.035

def direction(P):
    d=P.d; S=.04*(np.eye(d)+np.ones((d,d)))
    v=np.sign(P.signed_w) if P.case=='F5' else np.ones(d)
    v=v/np.sqrt(v@S@v)
    return v,S@v

def conditional_parameters(P,y,u,s):
    yy=y+s*P.b
    # Because u is constant on each sign group, the exact root is explicit.
    if P.case=='F5':
        pos=P.signed_w>0
        A=np.exp(yy[:,pos])@P.signed_w[pos]
        B=-(np.exp(yy[:,~pos])@P.signed_w[~pos])
        z=(.5*np.log(B/A)+np.arcsinh(P.strike/(2*np.sqrt(A*B))))/u[pos][0]
        xx=yy+z[:,None]*u
        g=np.exp(xx)*P.signed_w
    else:
        if P.case in ('F1','F2'): a=yy@P.w
        elif P.case=='F3': a=np.log(np.exp(yy)@P.w)
        else: a=yy.max(1)
        z=(np.log(P.strike)-a)/u[0]
        xx=yy+z[:,None]*u
        if P.case in ('F1','F2'):g=np.broadcast_to(P.strike*P.w,xx.shape)
        elif P.case=='F3':g=np.exp(xx)*P.w
        else:
            g=np.zeros_like(xx);g[np.arange(len(xx)),xx.argmax(1)]=P.strike
    q=np.einsum('ni,ij,nj->n',g,P.C,g)
    width=np.sqrt(FLOOR**2+s*q/((g@u)**2))
    return z,width

def sample(P,n,seed,kind='uniform'):
    if kind=='uniform': return states(P.d,n,seed),np.ones(n)
    if kind=='transport':
        S=.04*(np.eye(P.d)+np.ones((P.d,P.d)))
        return P.T*P.b+sobol_normal(P.d,n,seed)@np.linalg.cholesky(S+P.T*P.C).T,np.ones(n)
    if kind not in ('interface','interface-tie'):raise ValueError(kind)
    if n<16 or n%16:raise ValueError('n multiple of 16 required')
    if kind=='interface-tie' and P.case!='F4':kind='interface'
    # Deterministic stratification across scrambled independent Sobol blocks.
    # q has 1/2 mu and 1/2 layer mixture (F4 ties: 1/4 layers, 1/4 ties).
    v,u=direction(P)
    lmass=.25 if kind=='interface-tie' else .5
    blocks=[states(P.d,n//2,seed)]
    for k,s in enumerate(SCALES):
        m=int(n*lmass/len(SCALES))
        raw=states(P.d,m,seed+101+k)
        z=raw@v;y=raw-z[:,None]*u
        center,width=conditional_parameters(P,y,u,s)
        blocks.append(y+(center+width*z)[:,None]*u)
    # Pair-normal proposals condition a fixed pair contrast; mixture is exact.
    # IID pair indices (random, independent of each Sobol Gaussian point).
    pairs=np.array([(i,j) for i in range(P.d) for j in range(i)])
    if kind=='interface-tie':
        m=n//4;raw=states(P.d,m,seed+203)
        ids=np.random.default_rng(seed+204).integers(len(pairs),size=m)
        i,j=pairs[ids].T
        # z=(x_i-x_j)/sqrt(.08), u=sqrt(.02)*(ei-ej)
        z=(raw[np.arange(m),i]-raw[np.arange(m),j])/np.sqrt(.08)
        change=(.15-1)*z*np.sqrt(.02)
        raw[np.arange(m),i]+=change;raw[np.arange(m),j]-=change
        blocks.append(raw)
    x=np.vstack(blocks);z=x@v;y=x-z[:,None]*u
    logs=[np.full(n,np.log(.5))]
    for s in SCALES:
        center,width=conditional_parameters(P,y,u,s)
        logs.append(np.log(lmass/len(SCALES))-np.log(width)-.5*((z-center)/width)**2+.5*z*z)
    if kind=='interface-tie':
        i,j=pairs.T;zz=(x[:,i]-x[:,j])/np.sqrt(.08)
        logs.append(np.log(.25)-np.log(.15)+logsumexp(-.5*zz*zz*(1/.15**2-1),axis=1)-np.log(len(pairs)))
    w=np.exp(-logsumexp(np.stack(logs),axis=0))
    return x,w


def domination_constant(P):
    """Uniform density upper bound mu_s <= D mu_T, 0<=s<=T."""
    S=.04*(np.eye(P.d)+np.ones((P.d,P.d)))
    logD=.5*(np.linalg.slogdet(S+P.T*P.C)[1]-np.linalg.slogdet(S)[1]+P.T*P.b@np.linalg.solve(P.C,P.b))
    return np.exp(logD)
