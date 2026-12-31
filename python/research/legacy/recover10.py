"""Adaptive time separation in continuous slab strong-residual LS.
Inequality constraints imposed on sampled space-time rows, not output
clipping.  Elastic dual penalty prevents unbounded multipliers for
infeasible shape constraints.  Explicit price-only constant repair.
"""
import numpy as np
from scipy import linalg as la
from scipy.special import roots_legendre,comb
from scipy.optimize import minimize
from paper1_core import time_basis
from recovery5 import factor
from recovery8 import mesh8

BASE=np.array([.25,.5,.75,1.])
DENSE=np.arange(1,17)/16.
AUDIT=np.arange(1,32,2)/32.
def interp_nodes(p=6):return (1-np.cos(np.pi*np.arange(p+1)/p))/2
def time_cache(mesh,p=6):
    q=np.unique(np.r_[0.,BASE,DENSE,AUDIT,interp_nodes(p)])
    return np.unique((mesh[:-1,None]+np.diff(mesh)[:,None]*q).ravel())

def bernstein_matrix(q,p):
    q=np.asarray(q);j=np.arange(p+1)
    return (q[:,None]**j)*((1-q[:,None])**(p-j))*comb(p,j)
def bernstein_coeff(vals,nodes):
    return vals@la.inv(bernstein_matrix(nodes,len(nodes)-1)).T
def split_mid(coeff):
    """Exact de Casteljau subdivision of Bernstein polynomial coefficients."""
    n=coeff.shape[-1];c=coeff.copy();l=np.empty_like(c);r=np.empty_like(c)
    l[...,0]=c[...,0];r[...,-1]=c[...,-1]
    for k in range(1,n):
        c=.5*(c[...,:-1]+c[...,1:]);l[...,k]=c[...,0];r[...,n-1-k]=c[...,-1]
    return l,r
def hull_lower(coeff,nsub=2):
    a=[coeff]
    for _ in range(nsub):a=[b for c in a for b in split_mid(c)]
    return np.min(np.stack([c.min(-1) for c in a],-1),-1)

def separate(A,b,T,a,c0,X,groups,tol=1e-7,rounds=8,per_group=8,elastic=1e6):
    """Elastic minimum whitened correction with active row separation.
    Each selected row scaled by its whitened norm. Solution of finite
    slack problem, not a hard feasibility certificate for shape rows.
    """
    p=T.shape[1];r=A.shape[1];C=c0.reshape(p,r).T.copy()
    active=[];lam=np.empty(0);initial=float(np.maximum(b-A@(a[:,None]+C@T.T),0).max(initial=0))
    niter=0;I=0
    for I in range(rounds):
        gap=b-A@(a[:,None]+C@T.T)
        if gap.max(initial=0)<=tol:break
        new=[];nt=T.shape[0]
        for g in np.unique(groups):
            ri=np.where(groups==g)[0];sub=gap[ri];idx=np.flatnonzero(sub.ravel()>tol)
            if len(idx):
                k=idx[np.argsort(sub.ravel()[idx])[-per_group:]]
                new.extend((ri[k//nt]*nt+k%nt).tolist())
        old=active;active=sorted(set(active).union(new))
        if len(active)==len(old):break
        ir=np.asarray(active)//nt;it=np.asarray(active)%nt
        G=(T[it,:,None]*A[ir,None,:]).reshape(len(active),p*r)
        H=G@X;target=b[ir,it]-A[ir]@a-G@c0
        scale=np.maximum(la.norm(H,axis=1),1e-12)
        W=H/scale[:,None];z=target/scale
        # Strict convexity of soft dual: original whitened LS plus
        # quadratic slack penalty, in normalized active coordinates.
        M=W@W.T;M.flat[::len(M)+1]+=1/elastic
        warm=np.zeros(len(active));index={v:j for j,v in enumerate(active)}
        for j,v in enumerate(old):warm[index[v]]=lam[j]
        opt=minimize(lambda v:(.5*v@(M@v)-z@v,M@v-z),warm,method='L-BFGS-B',jac=True,
                     bounds=[(0,None)]*len(active),options={'maxiter':180,'ftol':1e-13,'gtol':1e-10,'maxcor':15})
        lam=opt.x;niter+=int(opt.nit)
        q=c0+X@(W.T@lam)
        if not np.isfinite(q).all():break
        C=q.reshape(p,r).T
    return C,dict(raw_max=initial,active_rows=len(active),dual_iterations=niter,separation_rounds=I+1)

def solve10(V,L,w,initial,t,data,repair,*,mode='shape_dense',p=6,mesh=None,Ffun=None,tol=1e-7,rounds=7,elastic=1e6,ridge=0.):
    """Use same slab LS as Stage 8/9; shape rows linear in polynomial coeffs.
    Coarse and dense share the same candidate shape functions and guards.
    Dense adds violated candidate time rows across the 16-node grid.
    Audit on 16 disjoint midpoints and Bernstein hull of degree-p
    interpolated margins, with sampled interpolation defect.
    """
    mesh=mesh8('dyadic') if mesh is None else np.asarray(mesh);r=V.shape[1];t=np.asarray(t)
    if mode not in ('price_dense','shape_coarse','shape_dense','none'):raise ValueError(mode)
    sw=np.sqrt(w/len(w));Q,R=la.qr(np.column_stack([V,L])*sw[:,None],mode='economic');A,B=R[:,:r],R[:,r:]
    z,wt=roots_legendre(max(12,2*p+2));q=(z+1)/2;wt=wt/2;T,D=time_basis(q,p);TV,_=time_basis(np.array([1.]),p)
    a=la.lstsq(V*sw[:,None],initial*sw,cond=1e-11)[0];out=np.empty((r,len(t)));der=np.empty_like(out)
    tc=BASE if mode=='shape_coarse' else DENSE;TC,_=time_basis(tc,p);TA,_=time_basis(AUDIT,p)
    nodes=interp_nodes(p);TN,_=time_basis(nodes,p);BV=bernstein_matrix(AUDIT,p)
    cache={};logs=[];traces=[];coefficients=[];Afull=data.A;groups=data.groups;np0=len(data.Aprice)
    Ap=data.Aprice;gp=Ap@repair
    if np.min(gp)<=0:raise ValueError('constant direction must be positive on price guards')
    # Enforce price constraints at the same nodes as other inequalities,
    # and audit all groups for every method.
    if mode=='price_dense':Ag=Afull[:np0];gg=groups[:np0]
    else:Ag=Afull;gg=groups
    for j,(left,right) in enumerate(zip(mesh[:-1],mesh[1:])):
        dt=right-left;key=round(dt,15)
        if key not in cache:
            mat=np.kron(np.sqrt(wt[:,None])*D/dt,A)+np.kron(np.sqrt(wt[:,None])*T,B)
            if ridge>0:mat=np.vstack((mat,np.sqrt(ridge)*np.kron(np.sqrt(wt[:,None])*T,A)))
            cache[key]=factor(mat)
        X,U,rank=cache[key];fq=0. if Ffun is None else Q.T@(sw[:,None]*Ffun(left+q*dt))
        rhs=(np.sqrt(wt[:,None])*(fq-B@a[:,None]).T).ravel()
        if ridge>0:rhs=np.r_[rhs,(-np.sqrt(ridge)*np.sqrt(wt[:,None])*(A@a[:,None]).T).ravel()]
        c0=X@(U.T@rhs);c=c0.reshape(p,r).T;repair_amount=0.
        b=data.rhs(left+tc*dt)
        if mode=='none':info=dict(raw_max=0.,active_rows=0,dual_iterations=0,separation_rounds=0)
        else:
            bb=b[:len(Ag)]
            c,info=separate(Ag,bb,TC,a,c0,X,gg,tol,rounds,8,elastic)
            # Price-only guaranteed sampled lower correction via constant.
            gap=b[:np0]-Ap@(a[:,None]+c@TC.T)
            repair_amount=max(0.,float(np.max(gap/(gp[:,None]*TC[None,:,0]))))
            if repair_amount>0:c[:,0]+=(repair_amount+1e-14)*repair
        gap=b-Afull@(a[:,None]+c@TC.T)
        ba=data.rhs(left+AUDIT*dt);audit_margin=Afull@(a[:,None]+c@TA.T)-ba
        m=Afull@(a[:,None]+c@TN.T)-data.rhs(left+nodes*dt)
        coeff=bernstein_coeff(m,nodes);lb=hull_lower(coeff,2);defect=np.max(abs(audit_margin-coeff@BV.T),axis=1)
        traces.append(a.copy());coefficients.append(c.copy())
        report=dict(slab=j,left=left,right=right,repair_shift=repair_amount,**info)
        for k in range(4):
            ir=groups==k;g1=np.maximum(gap[ir],0);g2=np.maximum(-audit_margin[ir],0)
            report.update({f'enforced_max_{k}':float(g1.max(initial=0)),f'audit_max_{k}':float(g2.max(initial=0)),
              f'enforced_fraction_{k}':float(np.mean(g1>tol)),f'audit_fraction_{k}':float(np.mean(g2>tol)),
              f'bernstein_poly_fraction_{k}':float(np.mean(lb[ir]>=-tol)),
              f'bernstein_screen_fraction_{k}':float(np.mean(lb[ir]-defect[ir]>=-tol)),f'interp_defect_max_{k}':float(defect[ir].max(initial=0))})
        logs.append(report)
        ix=(t>=left-1e-14)&((t<right-1e-14) if j<len(mesh)-2 else (t<=right+1e-14))
        tv,td=time_basis(np.clip((t[ix]-left)/dt,0,1),p);out[:,ix]=a[:,None]+c@tv.T;der[:,ix]=c@td.T/dt;a=a+(c@TV.T)[:,0]
    return out,der,dict(rank=r,unknowns=r*p*(len(mesh)-1),factorizations=len(cache),slabs=logs,trajectory=dict(mesh=mesh,trace=np.array(traces),coefficients=np.array(coefficients)),
                       guard_max_price=max(x['enforced_max_0'] for x in logs),guard_max_shape=max(x[f'enforced_max_{k}'] for x in logs for k in (1,2,3)),
                       audit_max_price=max(x['audit_max_0'] for x in logs),audit_max_shape=max(x[f'audit_max_{k}'] for x in logs for k in (1,2,3)),
                       price_infeasible_slabs=sum(x['enforced_max_0']>tol for x in logs),
                       shape_infeasible_slabs=sum(max(x[f'enforced_max_{k}'] for k in (1,2,3))>tol for x in logs),
                       active_rows=sum(x['active_rows'] for x in logs),repair_sum=sum(x['repair_shift'] for x in logs))
