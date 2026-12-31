"""Exact joint lognormal cumulants through order five for F3/F5.
Connected graph expansion avoids subtraction of nearly equal raw moments.
All feature derivatives are analytic in the original log-price generator.
"""
from itertools import combinations, combinations_with_replacement
from functools import lru_cache
from math import factorial
import numpy as np
from operator_basis import Jet, SCALES, EPS
from moment_basis import normpdf

@lru_cache(None)
def graph_masks(k):
    edges=list(combinations(range(k),2))
    masks=[]
    for mask in range(1<<len(edges)):
        if mask.bit_count()<k-1: continue
        reach={0}
        while True:
            new=reach | {j for e,(i,j) in enumerate(edges) if mask>>e&1 and i in reach} | {i for e,(i,j) in enumerate(edges) if mask>>e&1 and j in reach}
            if new==reach: break
            reach=new
        if len(reach)==k: masks.append(tuple(e for e in range(len(edges)) if mask>>e&1))
    return edges,masks

@lru_cache(None)
def multi_indices(d,k):
    idx=np.array(list(combinations_with_replacement(range(d),k)),dtype=int)
    counts=np.stack([(idx==j).sum(1) for j in range(d)],axis=1)
    mult=factorial(k)/np.prod(np.array([factorial(i) for i in range(k+1)])[counts],axis=1)
    return idx,counts,mult

def connected_weights(C,s,k):
    idx,counts,mult=multi_indices(len(C),k)
    edges,masks=graph_masks(k)
    M=np.expm1(s*C)
    factors=np.stack([M[idx[:,i],idx[:,j]] for i,j in edges],axis=1)
    connected=np.zeros(len(idx))
    for mask in masks:
        z=np.ones(len(idx))
        for e in mask:z*=factors[:,e]
        connected+=z
    return counts,mult*connected

def cumulant_jet(P,x,s,k,chunk=256):
    """k-th cumulant of sum_i w_i S_i(s), conditional on x.
    For k>=2 every monomial is exp(alpha dot x) times a signed constant;
    its A eigenvalue is b dot alpha + alpha^T C alpha/2.
    """
    if P.case not in ('F3','F5') or k not in (2,3,4,5):raise ValueError('weighted baskets, orders 2..5')
    if P.d>16:raise ValueError('dense degree-5 combinatorial cap d<=16')
    counts,c=connected_weights(P.C,s,k)
    w=P.w if P.case=='F3' else P.signed_w
    c=c*np.prod(w[None,:]**counts,axis=1)*np.exp(s*(counts@(P.r-P.div)))
    rate=counts@P.b+.5*np.sum((counts@P.C)*counts,axis=1)
    M=np.column_stack([c,c[:,None]*counts,c*rate])
    output=[]
    for st in range(0,len(x),chunk):
        output.append(np.exp(x[st:st+chunk]@counts.T)@M)
    y=np.vstack(output)
    return Jet(y[:,0],y[:,1:-1],y[:,-1],P.C)

def cumulant_bank(P,x,scales=SCALES,eps=EPS,orders=(4,5),mixed=False):
    from moment_basis import moments
    V=[];L=[];labels=[]
    for s in scales:
        m,v,k3=moments(P,x,s)
        ks={k:cumulant_jet(P,x,s,k) for k in orders}
        for e in eps:
            var=v+e*e;h=var.sqrt();z=(m-P.strike)/h;density=normpdf(z)
            for k in orders:
                # H^(k) = (-1)^(k-2) He_(k-2)(z) phi(z)/h^(k-1).
                if k==4:j=ks[k]*(z*z-1)*density/(24*(var*h))
                elif k==5:j=ks[k]*(3*z-z*z*z)*density/(120*var*var)
                else:raise ValueError('new directions are orders 4 and 5')
                V.append(j.v);L.append(P.r*j.v-j.a);labels.append(f'cumulant{k}({s},{e})')
            if mixed:
                j=k3*k3*(z*z*z*z-6*z*z+3)*density/(72*var*var*h)
                V.append(j.v);L.append(P.r*j.v-j.a);labels.append(f'cumulant3_squared({s},{e})')
    return np.column_stack(V),np.column_stack(L),labels
