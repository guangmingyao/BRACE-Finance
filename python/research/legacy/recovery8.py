"""Continuous Legendre slab least-squares for a forced correction.
Exactly the same space-time objective as Paper 1 / Stage 5, with
given forcing and optional time mesh; no time-difference scheme.
"""
import numpy as np
from scipy import linalg as la
from scipy.special import roots_legendre
from paper1_core import time_basis
from recovery5 import factor

def mesh8(kind='uniform'):
    if kind=='uniform':return np.linspace(0,1,65)
    if kind=='dyadic':
        edge=np.r_[0.,2.**np.arange(-14,1)]
        return np.concatenate([np.linspace(a,b,5)[:-1] for a,b in zip(edge[:-1],edge[1:])]+[np.array([1.])])
    raise ValueError(kind)
def quadrature_grid(mesh,n=7):
    z,w=roots_legendre(n);dt=np.diff(mesh)
    return (mesh[:-1,None]+dt[:,None]*(z+1)/2).ravel(),(dt[:,None]*w[None,:]/2).ravel()

def solve_forced(V,L,w,initial,t,p=6,mesh=None,Ffun=None):
    mesh=mesh8() if mesh is None else np.asarray(mesh)
    if mesh[0]!=0 or mesh[-1]!=1 or np.any(np.diff(mesh)<=0):raise ValueError('invalid mesh')
    r=V.shape[1];sw=np.sqrt(w/len(w));Q,R=la.qr(np.column_stack([V,L])*sw[:,None],mode='economic')
    A,B=R[:,:r],R[:,r:]
    nq=max(12,2*p+2);z,wt=roots_legendre(nq);q=(z+1)/2;wt=wt/2
    T,D=time_basis(q,p);TV,_=time_basis(np.array([1.]),p)
    a=la.lstsq(V*sw[:,None],initial*sw,cond=1e-11)[0];init=a.copy()
    out=np.empty((r,len(t)));der=np.empty_like(out);cache={}
    for j,(left,right) in enumerate(zip(mesh[:-1],mesh[1:])):
        dt=right-left;key=round(dt,15)
        if key not in cache:
            mat=np.kron(np.sqrt(wt[:,None])*D/dt,A)+np.kron(np.sqrt(wt[:,None])*T,B)
            cache[key]=factor(mat)
        fac=cache[key]
        fq=0. if Ffun is None else Q.T@(sw[:,None]*Ffun(left+q*dt))
        rhs=(np.sqrt(wt[:,None])*(fq-B@a[:,None]).T).ravel()
        c=(fac[0]@(fac[1].T@rhs)).reshape(p,r).T
        ix=(t>=left-1e-14)&((t<right-1e-14) if j<len(mesh)-2 else (t<=right+1e-14))
        tv,td=time_basis(np.clip((t[ix]-left)/dt,0,1),p)
        out[:,ix]=a[:,None]+c@tv.T;der[:,ix]=c@td.T/dt
        a=a+(c@TV.T)[:,0]
    return out,der,dict(rank=r,factorizations=len(cache),unknowns=r*p*(len(mesh)-1),initial_coeff=init)
