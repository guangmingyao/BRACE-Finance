"""Screened operator-adapted graph spaces and deterministic paired-row
D-optimal enrichment. All inputs are payoff/operator data, not prices."""
import numpy as np
from scipy import linalg as la
from enrich6 import repeated,compress,SHIFTS
from maxlift9 import source_actions
from stable9 import augment_constant
from paper1_core import svd_basis

GAMMA=.03
KAPPA=4.
RTOL=1.e-8

def graph(V,L,w=None):
    n=len(V);w=np.ones(n) if w is None else np.asarray(w)
    return np.vstack((V,GAMMA*L))*np.tile(np.sqrt(w/np.sum(w)),2)[:,None]

def pair_rows(V,L):return np.stack((V,GAMMA*L),axis=1)

def doptimal(V,L,pools,quota=128,ridge=1e-6):
    """One graph pair per state, add equal quota per pool in round-robin
    order. D-optimal gain log det(I+U M^-1 U^T). Exact paired update,
    fixed ridge on column-scaled initial average graph; never select twice."""
    n=len(V);X=pair_rows(V,L)
    norms=np.sqrt(np.mean(np.sum(X*X,axis=1),axis=0))
    scale=np.maximum(norms,max(norms.max()*1e-10,1e-30))
    X=X/scale/np.sqrt(n);Z=X.reshape(-1,X.shape[-1])
    G=Z.T@Z+ridge*np.eye(Z.shape[1])
    pairs=[pair_rows(v,l)/scale/np.sqrt(n) for v,l in pools]
    chosen=[[] for _ in pools];logs=[]
    for step in range(quota):
        for j,U in enumerate(pairs):
            # Recompute SPD factor each iteration instead of unstable
            # subtraction on inverse normal equations.
            chol=la.cholesky((G+G.T)/2,lower=True)
            Y=la.solve_triangular(chol,U.reshape(-1,U.shape[-1]).T,lower=True).T.reshape(U.shape)
            a=np.sum(Y[:,0]**2,axis=1);b=np.sum(Y[:,1]**2,axis=1);c=np.sum(Y[:,0]*Y[:,1],axis=1)
            gain=np.log1p(a+b+np.maximum(a*b-c*c,0.))
            gain[chosen[j]]=-np.inf;k=int(np.argmax(gain))
            assert np.isfinite(gain[k]);chosen[j].append(k)
            logs.append(dict(step=step,pool=j,index=k,logdet_gain=float(gain[k]),candidate_max=float(np.max(gain))))
            G+=U[k].T@U[k]
    return [np.asarray(i,dtype=int) for i in chosen],logs

def screen(V,L,cal,B=None,constant=None,kappa=KAPPA,rtol=RTOL):
    """Joint-scaled SVD, train whitening, sequential lawwise spectral
    restriction. Every retained nonconstant function f satisfies
    ||f||_graph,cal_j <= kappa ||f||_graph,train for each finite law j.
    When exact constant e is appended, train orthogonality implies a
    whole-span bound sqrt(1+kappa^2). No continuum claim."""
    m=V.shape[1];B=np.eye(m) if B is None else B.copy()
    A=graph(V,L);calA=[graph(v,l) for v,l in cal]
    e=None
    if constant is not None:
        e=np.asarray(constant,dtype=float);e=e/la.norm(A@e)
        B=B-np.outer(e,(A@e)@(A@B))
    H=np.vstack([A@B]+[a@B for a in calA])/np.sqrt(len(calA)+1)
    norms=la.norm(H,axis=0);ids=np.flatnonzero(norms>max(norms.max(initial=0)*1e-12,1e-30))
    if not len(ids):
        if e is None:raise ValueError("empty graph space")
        return e[:,None],dict(initial_columns=B.shape[1],joint_rank=0,train_rank=0,kept_ranks=[],max_ratios=[])
    _,s,vt=la.svd(H[:,ids]/norms[ids],full_matrices=False);k=s>s[0]*rtol
    W=B[:,ids]@(vt[k].T/s[k]/norms[ids,None]);joint=W.shape[1]
    _,s,vt=la.svd(A@W,full_matrices=False);k=s>s[0]*rtol
    W=W@(vt[k].T/s[k]);train=W.shape[1]
    ranks=[];before=[]
    for a in calA:
        if W.shape[1]==0:ranks.append(0);before.append(0.);continue
        _,s,vt=la.svd(a@W,full_matrices=False);before.append(float(s[0]))
        good=s<=kappa*(1+1e-12);W=W@vt[good].T;ranks.append(W.shape[1])
    if e is not None:W=np.column_stack((W,e))
    if W.shape[1]==0:raise ValueError("all graph directions rejected")
    ratios=[float(la.svdvals(a@W)[0]) for a in calA]
    return W,dict(initial_columns=B.shape[1],joint_rank=joint,train_rank=train,kept_ranks=ranks,
                  pre_screen_ratios=before,max_ratios=ratios,train_identity_error=float(np.max(abs((A@W).T@(A@W)-np.eye(W.shape[1])))))

def basis(P,X,V,L,Xs,Vs,Ls,make_source,nassets,cal=None):
    """Legacy action span as in Stage 11/12; optionally pre-screen raw bank
    and post-screen enriched action/anchor union. Rank ceiling 36+1+2a."""
    nv=V.shape[1]-2*nassets-1;w=np.ones(len(V));v=V[:,:nv];l=L[:,:nv];vs=Vs[:,:nv];ls=Ls[:,:nv]
    cdata=[];W=np.eye(nv)
    if cal is not None:
        W,log=screen(v,l,[(a[:,:nv],b[:,:nv]) for a,b in cal]);cdata.append(dict(stage='raw',**log))
    A=v@W;B=l@W;As=vs@W;Bs=ls@W
    bx,act=repeated(A,B,w,P.payoff(X),As,Bs,P.payoff(Xs),tuple(np.r_[SHIFTS,4096.,16384.]),3)
    f,src=source_actions(A,B,w,make_source(X),As,Bs,make_source(Xs))
    C0=compress(v,l,w,36,W@np.column_stack((bx,f)))
    ca,_=augment_constant(V[:,:nv+1],L[:,:nv+1],w,C0,P.r)
    B=la.block_diag(ca,np.eye(2*nassets));e=np.eye(V.shape[1])[:,nv]
    if cal is None:
        C=B@svd_basis(V@B,L@B,w,B.shape[1],GAMMA,1e-12)
        repair=la.lstsq(C,e,cond=1e-12)[0]
        if np.max(abs(V@C@repair-1))>1e-8:repair=la.lstsq(V@C,np.ones(len(V)),cond=1e-12)[0]
    else:
        C,log=screen(V,L,cal,B,e);cdata.append(dict(stage='enriched',**log))
        repair=np.zeros(C.shape[1]);repair[-1]=la.norm(graph(V,L)@e)
    if np.max(abs(V@C@repair-1))>2e-6:raise AssertionError("constant repair unavailable")
    return C,repair,cdata,act,src

def diagnostic(V,L,C,probes):
    """Graph spectral transfer and state-wise leverage in training-whitened
    coordinates. SVD rank threshold is explicitly reported."""
    A=graph(V@C,L@C);_,s,vt=la.svd(A,full_matrices=False);k=s>s[0]*1e-10;W=vt[k].T/s[k]
    result=[]
    for name,v,l in probes:
        A2=graph(v@C@W,l@C@W);sv=la.svdvals(A2)
        e=np.sum((v@C@W)**2+(GAMMA*l@C@W)**2,axis=1)
        result.append(dict(law=name,diagnostic_rank=int(k.sum()),spectral_ratio=float(sv[0]),mean_leverage=float(e.mean()),q99_leverage=float(np.quantile(e,.99)),max_leverage=float(e.max()),max_operator_row=float(np.max(la.norm(l@C@W,axis=1)))))
    return result
