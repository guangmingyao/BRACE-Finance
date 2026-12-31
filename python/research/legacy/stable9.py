"""Constrained and regularized strong residual recovery in continuous slabs.
The original Stage 8 algorithm is reproduced when ridge=0, bounds=None.
No reference prices are used.  Inequality enforcement is on specified
space-time samples only, and the solver reports residual violations.
"""
import numpy as np
from scipy import linalg as la
from scipy.special import roots_legendre
from scipy.optimize import minimize
from paper1_core import time_basis
from recovery5 import factor
from recovery8 import mesh8

def whitened_projection(H,b,max_outer=10,tol=1e-10,max_active_per_round=18):
    """Minimize ||d||^2/2 subject to H d >= b in whitened LS coordinates.
    Row normalize for conditioning; working set dual NN quadratic solves.
    Return original-unit feasibility and iterations, never clip predictions.
    """
    if H is None:return np.zeros(0),0,0,False
    n,k=H.shape;delta=np.zeros(k)
    # Preserve original units in constraint checking; normalize active rows only.
    scale=np.maximum(la.norm(H,axis=1),1e-20)
    active=[];lam=np.zeros(0);nit=0
    for outer in range(max_outer):
        gap=b-H@delta
        if gap.max(initial=0)<=tol:return delta,outer,float(max(0,gap.max(initial=0))),True
        ids=np.where(gap>tol)[0]
        # Mix absolute and relative pressure; prevent tiny norm rows starving others.
        score=gap[ids]/np.sqrt(scale[ids])
        new=ids[np.argsort(score)[-max_active_per_round:]]
        old=active;active=sorted(set(active).union(new.tolist()))
        if len(active)==len(old) and outer>0:break
        W=H[active]/scale[active,None];z=b[active]/scale[active]
        # Dual maximize z·lambda - ||W^T lambda||²/2, lambda>=0.
        warm=np.zeros(len(active));mp={v:i for i,v in enumerate(active)}
        for j,v in enumerate(old):warm[mp[v]]=lam[j]
        gram=W@W.T
        opt=minimize(lambda l:(.5*l@(gram@l)-z@l,gram@l-z),warm,jac=True,
                     bounds=[(0,None)]*len(active),method='L-BFGS-B',
                     options={'ftol':1e-14,'gtol':1e-11,'maxiter':300,'maxcor':15})
        lam=opt.x;delta=W.T@lam;nit+=int(opt.nit)
        if not np.isfinite(delta).all():return np.zeros(k),outer,float(max(0,b.max(initial=0))),False
    gap=b-H@delta
    return delta,outer+1,float(max(0,gap.max(initial=0))),bool(gap.max(initial=0)<=tol)

def solve9(V,L,w,initial,t,p=6,mesh=None,Ffun=None,*,ridge=0.,guard=None,
           boundsfun=None,ellfun=None,mode='lower',tol=1e-10,repair=None,
           max_outer=8):
    """Solve each continuous polynomial slab, enforcing sampled inequalities.
    ridge adds integral(lambda*|V z|²) to the residual LS, NOT a shift of
    the generator. guard carries basis values on independently selected x.
    repair is a verified positive coefficient direction, optional for lower-only.
    """
    mesh=mesh8('dyadic') if mesh is None else np.asarray(mesh);r=V.shape[1];t=np.asarray(t)
    if mesh[0]!=0 or mesh[-1]!=1 or np.any(np.diff(mesh)<=0):raise ValueError('invalid mesh')
    if mode not in ('lower','box','positive'):raise ValueError(mode)
    if guard is not None and boundsfun is None:raise ValueError('constraint bound function required')
    sw=np.sqrt(w/len(w));Q,R=la.qr(np.column_stack([V,L])*sw[:,None],mode='economic')
    A,B=R[:,:r],R[:,r:];nq=max(12,2*p+2);z,wt=roots_legendre(nq);q=(z+1)/2;wt=wt/2
    T,D=time_basis(q,p);TV,_=time_basis(np.array([1.]),p)
    a=la.lstsq(V*sw[:,None],initial*sw,cond=1e-11)[0];init=a.copy()
    out=np.empty((r,len(t)));der=np.empty_like(out);cache={};logs=[]
    tc=np.array([.25,.5,.75,1.]);TC,_=time_basis(tc,p)
    G=None if guard is None else np.kron(TC,guard)
    gpos=None if repair is None or guard is None else guard@repair
    if gpos is not None and (gpos.min()<=0 or mode=='box'):raise ValueError('invalid positive repair direction')
    if guard is not None:
        l0,h0=boundsfun(np.array([0.]));e0=0. if ellfun is None else ellfun(np.array([0.]))
        val=guard@a[:,None]+e0
        initial_violation=float(np.maximum(l0-val,0).max())
        if mode=='box':initial_violation=max(initial_violation,float(np.maximum(val-h0,0).max()))
    else:initial_violation=0.
    for j,(left,right) in enumerate(zip(mesh[:-1],mesh[1:])):
        dt=right-left;key=round(dt,15)
        if key not in cache:
            mat=np.kron(np.sqrt(wt[:,None])*D/dt,A)+np.kron(np.sqrt(wt[:,None])*T,B)
            if ridge>0:mat=np.vstack((mat,np.sqrt(ridge)*np.kron(np.sqrt(wt[:,None])*T,A)))
            X,U,rank=factor(mat)
            H=None if G is None else G@X
            if H is not None and mode=='box':H=np.vstack((H,-H))
            cache[key]=(X,U,rank,H)
        X,U,rank,H=cache[key]
        fq=0. if Ffun is None else Q.T@(sw[:,None]*Ffun(left+q*dt))
        rhs=(np.sqrt(wt[:,None])*(fq-B@a[:,None]).T).ravel()
        if ridge>0:rhs=np.r_[rhs,(-np.sqrt(ridge)*np.sqrt(wt[:,None])*(A@a[:,None]).T).ravel()]
        whiten=U.T@rhs;c0=X@whiten;c=c0.copy();repair_shift=0.;before=after=0.;iters=0;ok=True
        if G is not None:
            times=left+tc*dt;lo,hi=boundsfun(times)
            e=0. if ellfun is None else ellfun(times)
            trace=guard@a[:,None]+e
            b=(lo-trace).T.ravel()-G@c0
            if mode=='box':b=np.r_[b,(trace-hi).T.ravel()+G@c0]
            before=float(max(0,b.max(initial=0)))
            if before>tol:
                dz,iters,after,ok=whitened_projection(H,b,max_outer=max_outer,tol=tol)
                c=c0+X@dz
            c=c.reshape(p,r).T
            pred=guard@(a[:,None]+c@TC.T)+e
            # A correction in a verified positive spatial direction, with
            # time antiderivative T_1(q)=2q. Feasible for lower bounds only.
            if gpos is not None:
                repair_shift=max(0.,float(np.max((lo-pred)/(gpos[:,None]*TC[None,:,0]))))
                if repair_shift>0:c[:,0]+=(repair_shift+1e-14)*repair
                pred=guard@(a[:,None]+c@TC.T)+e
            after=float(np.maximum(lo-pred,0).max())
            if mode=='box':after=max(after,float(np.maximum(pred-hi,0).max()))
            ok=after<=tol
        else:c=c.reshape(p,r).T
        ix=(t>=left-1e-14)&((t<right-1e-14) if j<len(mesh)-2 else (t<=right+1e-14))
        tv,td=time_basis(np.clip((t[ix]-left)/dt,0,1),p)
        out[:,ix]=a[:,None]+c@tv.T;der[:,ix]=c@td.T/dt
        a=a+(c@TV.T)[:,0]
        logs.append(dict(slab=j,left=left,right=right,raw_violation=before,final_violation=after,repair_shift=repair_shift,
                         active_iterations=iters,feasible=ok,numerical_rank=rank))
        if not np.isfinite(a).all() or la.norm(a)>1e100:raise FloatingPointError('coefficient instability')
    return out,der,dict(rank=r,factorizations=len(cache),unknowns=r*p*(len(mesh)-1),initial_coeff=init,
                     initial_violation=initial_violation,guard_max_violation=max(x['final_violation'] for x in logs),
                     guard_raw_violation=max(x['raw_violation'] for x in logs),failed_slabs=sum(not x['feasible'] for x in logs),
                     repair_total=sum(x['repair_shift'] for x in logs),active_iterations=sum(x['active_iterations'] for x in logs),slabs=logs)

def augment_constant(V,L,w,C,r):
    """Append a constant to the raw bank, orthogonalize including constant.
    Constant direction is explicitly present, not an output price clip.
    """
    from paper1_core import svd_basis
    r0=C.shape[0]
    B=np.zeros((r0+1,C.shape[1]+1));B[:-1,:-1]=C;B[-1,-1]=1.
    # No truncation of the candidate span except numerical rank threshold.
    W=svd_basis(V@B,L@B,w,B.shape[1],.03,1e-12)
    D=B@W
    target=np.zeros(r0+1);target[-1]=1
    coeff=la.lstsq(D,target,cond=1e-11)[0]
    # In case constant is already in the original raw bank, ensure positive
    # evaluation via spatial LS, not exact raw-coordinate representability.
    if np.max(np.abs(V@D@coeff-1))>1e-8:coeff=la.lstsq(V@D,np.ones(len(V)),cond=1e-12)[0]
    return D,coeff
