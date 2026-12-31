"""Stage-1 whole-space port: no boundary data, no payoff smoothing, no new
algorithm. Paper 1's three numerical routines used without changes.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np
from scipy import linalg as la
from numpy.polynomial.legendre import legval, legder
from paper1_core import svd_basis,shifted,strong

def bank(P,x,degree=6,pair_degree=2):
    """Generic polynomial working space, scaled log coordinates.
    Constant, degree-1..p univariate terms, and all degree-2 pair products.
    L values are analytic, including all mixed derivatives.
    """
    x=np.asarray(x); n,d=x.shape
    scale=.35
    z=x/scale
    v=[np.ones(n)]; l=[P.r*np.ones(n)]
    for i in range(d):
        for k in range(1,degree+1):
            c=np.eye(degree+1)[k]
            f=legval(z[:,i],c)
            g=legval(z[:,i],legder(c))/scale
            h=legval(z[:,i],legder(c,2))/scale**2 if k>=2 else np.zeros(n)
            v.append(f);l.append(-.5*P.C[i,i]*h-P.b[i]*g+P.r*f)
    if pair_degree==2:
        for i in range(d):
            for j in range(i):
                f=z[:,i]*z[:,j]
                v.append(f)
                l.append(P.r*f-P.C[i,j]/scale**2-(P.b[i]*z[:,j]+P.b[j]*z[:,i])/scale)
    return np.column_stack(v),np.column_stack(l)

def recover(P,V,L,Vv,Lv,initial,times,rank,degree_t,slabs,graph=.03):
    w=np.ones(len(V))
    B=svd_basis(V,L,w,rank,graph,1e-10)
    V,L,Vv,Lv=(a@B for a in (V,L,Vv,Lv))
    coef=la.lstsq(V,initial,cond=1e-11)[0]
    Z,DZ,local_rank,ncoef=strong(V,L,w,lambda t:np.zeros((len(V),len(t))),times,degree_t,slabs,coef)
    return Vv@Z,Vv@DZ+Lv@Z,Vv,dict(rank=V.shape[1],local_rank=local_rank,space_time_unknowns=ncoef)
