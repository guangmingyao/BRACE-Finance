"""Exact function bodies extracted from the submitted BRACE-PDE reproduction package.
framework.py: svd_basis, shifted; run_combined.py: time_basis, strong.
No changes to these routines. Only imports consolidated.
Original author: Guangming Yao.
"""
import numpy as np
from scipy import linalg as la
from scipy.special import roots_legendre
from numpy.polynomial.legendre import legvander, legval, legder


def svd_basis(V,L,w,cap,graph=.03,rtol=1e-10,normalize=True):
    """Graph-weighted SVD with optional per-column equilibration."""
    X=np.vstack([V,graph*L])*np.tile(np.sqrt(w/len(w)),2)[:,None] if graph else V*np.sqrt(w/len(w))[:,None]
    norm=la.norm(X,axis=0);idx=np.flatnonzero(norm>max(norm.max()*1e-12,1e-300))
    if len(idx)==0:raise ValueError('empty candidate span')
    sc=norm[idx] if normalize else np.ones(len(idx));_,s,T=la.svd(X[:,idx]/sc,full_matrices=False)
    r=min(cap,int(np.sum(s>s[0]*rtol)))
    C=np.zeros((V.shape[1],r));C[idx]=T[:r].T/sc[:,None]/s[:r]
    return C

def shifted(V,L,w,S,shifts,powers,kind='power',Sv=None,Vv=None,Lv=None,wv=None):
    """Full spatial operator sampled least squares recurrence.
    k=1 solves (L+sigma)q=sigma*h.
    k>1 solves against sigma*q (power) or (L-sigma)q (Cayley).
    Returns coefficient columns and independent diagnostics when available.
    """
    sw=np.sqrt(w/len(w));C=[];tr=[];va=[]
    for sig in shifts:
        A=(L+sig*V)*sw[:,None];sc=np.maximum(la.norm(A,axis=0),1e-300)
        U,s,W=la.svd(A/sc,full_matrices=False);k=s>s[0]*1e-12
        inv=(W[k].T/s[k])@U[:,k].T/sc[:,None]
        R=sig*S;Rv=None if Sv is None else sig*Sv
        for j in range(powers):
            B=inv@(R*sw[:,None]);C.append(B);tr.append(la.norm((A@B-R*sw[:,None]))/max(la.norm(R*sw[:,None]),1e-300))
            if Rv is not None:
                swv=np.sqrt(wv/len(wv));va.append(la.norm(((Lv+sig*Vv)@B-Rv)*swv[:,None])/max(la.norm(Rv*swv[:,None]),1e-300))
                Rv=(sig*Vv if kind=='power' else Lv-sig*Vv)@B
            R=(sig*V if kind=='power' else L-sig*V)@B
    return np.column_stack(C),max(tr),max(va) if va else np.nan

def time_basis(t,p):
    z=2*t-1;v=legvander(z,p)[:,1:]-(-1.)**np.arange(1,p+1);dv=np.column_stack([2*legval(z,legder(np.eye(p+1)[k])) for k in range(1,p+1)]);return v,dv

def strong(V,L,w,Ffun,t,p,slabs,initial):
    # continuous local time-polynomial residual minimization; same formulation as v2 slabs.
    r=V.shape[1]; sw=np.sqrt(w/len(w));Q,R=la.qr(np.column_stack([V,L])*sw[:,None],mode='economic');A,B=R[:,:r],R[:,r:];nq=max(12,2*p+2);z,wt=roots_legendre(nq);q=(z+1)/2;wt=wt/2;T,D=time_basis(q,p);TV,DV=time_basis(np.array([1.]),p);out=np.empty((r,len(t)));der=np.empty_like(out);a=initial.copy();dt=1/slabs
    mat=np.kron(np.sqrt(wt[:,None])*D/dt,A)+np.kron(np.sqrt(wt[:,None])*T,B);sc=np.maximum(la.norm(mat,axis=0),1e-30);U,s,W=la.svd(mat/sc,full_matrices=False);keep=s>s[0]*1e-12;inv=(W[keep].T/s[keep])@U[:,keep].T/sc[:,None]
    for j in range(slabs):
        fq=Q.T@(sw[:,None]*Ffun((j+q)*dt));rhs=(np.sqrt(wt[:,None])*(fq-B@a[:,None]).T).ravel();c=(inv@rhs).reshape(p,r).T
        ix=(t>=j*dt-1e-14)&((t<(j+1)*dt-1e-14) if j<slabs-1 else (t<=1+1e-14));tv,td=time_basis(np.clip(t[ix]/dt-j,0,1),p);out[:,ix]=a[:,None]+c@tv.T;der[:,ix]=c@td.T/dt;a=a+(c@TV.T)[:,0]
    return out,der,int(sum(keep)),r*p*slabs
