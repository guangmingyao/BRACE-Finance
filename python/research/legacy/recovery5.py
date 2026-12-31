"""Space-time recovery with optional graded slabs and sampled positivity.
The original Paper 1 core is retained unchanged. No reference price used.
"""
import numpy as np
from scipy import linalg as la
from scipy.special import roots_legendre
from paper1_core import time_basis

def factor(mat):
    sc=np.maximum(la.norm(mat,axis=0),1e-30)
    U,s,W=la.svd(mat/sc,full_matrices=False)
    keep=s>s[0]*1e-12
    # map whitened coordinates to original variables, and to residual space
    return (W[keep].T/s[keep])/sc[:,None],U[:,keep],int(sum(keep))

def fit_positive(A,b,G,h,maxiter=12,tol=1e-10,fac=None):
    """Minimize LS, enforcing G a>=h on sampled rows by a dual
    working set. Solve minimum-norm correction in whitened coordinates.
    Active rows are added from most violated inequalities. Failure is
    reported; never silently clip a prediction or assume positivity.
    """
    X,U,_=factor(A) if fac is None else fac
    z=U.T@b; a=X@z
    if G is None:return a,0,0.
    M=G@X;target=h-G@a
    active=[];delta=np.zeros(len(z))
    for it in range(maxiter):
        viol=target-M@delta
        if viol.max(initial=0)<=tol:return X@(z+delta),it,float(max(0,viol.max(initial=0)))
        # Add up to 12 most violated rows; keep through iterations.
        idx=np.argsort(viol)[::-1][:12];active=sorted(set(active).union(idx[viol[idx]>tol]))
        H=M[active];c=target[active]
        # Dual minimize .5||H.T lambda||^2-c'lambda, lambda>=0.
        # Use bounded L-BFGS in active dual; scaling avoids tiny rows.
        from scipy.optimize import minimize
        norm=np.maximum(la.norm(H,axis=1),1e-14); H=H/norm[:,None];c=c/norm
        def fun(lam):
            q=H.T@lam
            return .5*(q@q)-c@lam,H@q-c
        opt=minimize(fun,np.zeros(len(active)),jac=True,bounds=[(0,None)]*len(active),method='L-BFGS-B',
                     options={'maxiter':500,'ftol':1e-14,'gtol':1e-10})
        delta=H.T@opt.x
    return X@(z+delta),maxiter,float(max(0,(target-M@delta).max(initial=0)))

def solve(V,L,w,initial,t,p,slabs,beta=1.,pos=None,mesh_kind="power",repair=True):
    r=V.shape[1];sw=np.sqrt(w/len(w));Q,R=la.qr(np.column_stack([V,L])*sw[:,None],mode='economic')
    A,B=R[:,:r],R[:,r:];nq=max(12,2*p+2);z,wt=roots_legendre(nq);q=(z+1)/2;wt=wt/2
    T,D=time_basis(q,p);TV,_=time_basis(np.array([1.]),p)
    # Positivity constraints at 3 time nodes including right endpoint.
    # Incoming initial value is also constrained at the same spatial nodes.
    tc=np.array([.25,.65,1.]);PC,_=time_basis(tc,p)
    repair_total=0.;raw_violation=0.;pdir=None
    if pos is not None and repair:
        pdir=la.lstsq(pos,np.ones(len(pos)),cond=1e-11)[0]
        if (pos@pdir).min()<=.1:raise ValueError("no verified positive direction on constraint grid")
    if pos is None:a=la.lstsq(V*sw[:,None],initial*sw,cond=1e-11)[0];viol=0.
    else:a,_,viol=fit_positive(V*sw[:,None],initial*sw,pos,np.zeros(len(pos)),maxiter=25)
    raw_violation=viol
    if pdir is not None:
        shift=max(0.,np.max(-(pos@a)/(pos@pdir)))+1e-13
        a+=shift*pdir;repair_total+=shift;viol=max(0.,float(-(pos@a).min()))
    init=a.copy();out=np.empty((r,len(t)));der=np.empty_like(out)
    if mesh_kind=="dyadic":
        edges=np.r_[0.,2.**np.arange(-8,1)]
        mesh=np.concatenate([np.linspace(a,b,5)[:-1] for a,b in zip(edges[:-1],edges[1:])]+[np.array([1.])]);slabs=len(mesh)-1
    else:mesh=np.linspace(0,1,slabs+1)**beta
    cache={};numfac=0;maxviol=viol;iterations=0
    G=None if pos is None else np.kron(PC,pos)
    for j,(left,right) in enumerate(zip(mesh[:-1],mesh[1:])):
        dt=right-left;key=round(dt,15)
        if key not in cache:
            mat=np.kron(np.sqrt(wt[:,None])*D/dt,A)+np.kron(np.sqrt(wt[:,None])*T,B)
            fac=factor(mat);cache[key]=(mat,fac);numfac+=1
        mat,fac=cache[key]
        rhs=(np.sqrt(wt[:,None])*(-B@a[:,None]).T).ravel()
        if pos is None:c=(fac[0]@(fac[1].T@rhs)).reshape(p,r).T
        else:
            vec,it,v=fit_positive(mat,rhs,G,np.tile(-pos@a,len(tc)),fac=fac)
            raw_violation=max(raw_violation,v);iterations+=it;c=vec.reshape(p,r).T
            if pdir is not None:
                values=pos@(a[:,None]+c@PC.T)
                direction=(pos@pdir)[:,None]*PC[None,:,0]
                shift=max(0.,np.max(-values/direction))+1e-13
                c[:,0]+=shift*pdir;repair_total+=shift
                v=max(0.,float(-(pos@(a[:,None]+c@PC.T)).min()))
            maxviol=max(maxviol,v)
        ix=(t>=left-1e-14)&((t<right-1e-14) if j<slabs-1 else (t<=right+1e-14))
        tv,td=time_basis(np.clip((t[ix]-left)/dt,0,1),p)
        out[:,ix]=a[:,None]+c@tv.T;der[:,ix]=c@td.T/dt
        a=a+(c@TV.T)[:,0]
        # Factor reuse for uniform slabs, avoid storing all nonuniform factors.
        if beta!=1. and mesh_kind!="dyadic":cache.clear()
    return out,der,dict(factorizations=numfac,rank=r,unknowns=r*p*slabs,
                        sampled_constraint_violation=maxviol,active_iterations=iterations,
                        initial_coeff=init,repair_total=repair_total,raw_constraint_violation=raw_violation)
