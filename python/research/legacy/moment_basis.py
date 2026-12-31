"""Exploratory moment-adapted enrichment for weighted-sum payoffs.
Only exact moments of the prescribed underlying weighted sum are
computed, not option-price reference samples. Full generator on every
feature is evaluated analytically. Moment matching is an established
approximation principle; using it here is a basis construction.
"""
import numpy as np
from scipy.special import ndtr
from operator_basis import Jet,H,operator_bank,EPS,SCALES

def logjet(a):
    return a.unary(np.log(a.v),1/a.v,-1/a.v**2)

def normcdf(a):
    density=np.exp(-a.v**2/2)/np.sqrt(2*np.pi)
    return a.unary(ndtr(a.v),density,-a.v*density)

def normpdf(a):
    density=np.exp(-a.v**2/2)/np.sqrt(2*np.pi)
    return a.unary(density,-a.v*density,(a.v*a.v-1)*density)

def moments(P,x,s,third=True):
    if P.case not in ('F3','F5'):raise ValueError('weighted-sum cases only')
    k=P.r-P.div
    w=P.w if P.case=='F3' else P.signed_w
    a=np.exp(x+s*k)*w
    mean=Jet(a.sum(1),a,a@k,P.C)
    M=np.expm1(s*P.C);Ma=a@M
    variance=Jet(np.sum(a*Ma,1),2*a*Ma,2*np.sum(a*Ma*k,1)+np.einsum('ni,ij,nj->n',a,M*P.C,a,optimize=True),P.C)
    if not third:return mean,variance,None
    if P.d>32:raise ValueError('third-moment dense tensor cap (d<=32)')
    u=M[:,:,None];v=M[:,None,:];w=M[None,:,:]
    T=u*v+u*w+v*w+u*v*w
    K=k[:,None,None]+k[None,:,None]+k[None,None,:]+P.C[:,:,None]+P.C[:,None,:]+P.C[None,:,:]
    Ta=np.einsum('ijk,nj,nk->ni',T,a,a,optimize=True)
    at=np.einsum('ijk,nj,nk->ni',T*K,a,a,optimize=True)
    mu3=Jet(np.sum(a*Ta,1),3*a*Ta,np.sum(a*at,1),P.C)
    return mean,variance,mu3

def moment_bank(P,x,third=True):
    V=[];L=[];labels=[]
    for s in SCALES:
        m,v,mu3=moments(P,x,s,third)
        for e in EPS:
            var=v+e**2;h=var.sqrt();g=m-P.strike
            j=H(g,h)
            V.append(j.v);L.append(P.r*j.v-j.a);labels.append(f'normal-moment({s},{e})')
            if P.case=='F3':
                # Moment-matched lognormal call, not the arithmetic basket reference.
                nu=logjet(var/(m*m)+1.)
                sd=nu.sqrt()
                d2=(logjet(m/P.strike)-.5*nu)/sd
                j=m*normcdf(d2+sd)-normcdf(d2)*P.strike
                V.append(j.v);L.append(P.r*j.v-j.a);labels.append(f'lognormal-moment({s},{e})')
            if third:
                # Third central-moment correction to the smoothed call.
                # Store separately so the PDE fit decides its coefficient.
                z=g/h
                j=(-1./6)*mu3*z*normpdf(z)/var
                V.append(j.v);L.append(P.r*j.v-j.a);labels.append(f'skew-moment({s},{e})')
    return np.column_stack(V),np.column_stack(L),labels

def moment_union(P,x,base='payoff'):
    V,L,k=operator_bank(P,x,base)
    A,B,j=moment_bank(P,x)
    return np.column_stack((V,A)),np.column_stack((L,B)),k+j
