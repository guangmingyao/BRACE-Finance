"""Stage 11: state/time-diverse shape descent in a sampled slab residual budget.

Same Legendre space-time residual and original generator. A price-feasible
continuation from the CURRENT incoming trace defines the local LS budget.
A whitened trust-ball linear minimizer, repaired for sampled price bounds,
is shrunk toward that continuation. Convex line search accepts only a
decrease in balanced sampled shape slack. Neither price references nor
validation truth enter this recovery.
"""
import numpy as np
from scipy import linalg as la
from scipy.special import roots_legendre
from scipy.optimize import minimize
from paper1_core import time_basis
from recovery5 import factor
from recovery8 import mesh8
from recover10 import separate,DENSE,AUDIT

GROUPS=(1,2,3)
def flat(c):return c.T.ravel()
def matrix(v,r):return v.reshape(-1,r).T
def price_repair(c,a,A,b,T,repair):
    """Constant-direction repair at all sampled price nodes, preserving a."""
    v=A@repair;den=v[:,None]*T[None,:,0]
    if np.min(den)<=0:raise ValueError('nonpositive repair direction')
    h=max(0.,float(np.max((b-A@(a[:,None]+c@T.T))/den)))
    d=c.copy()
    if h>0:d[:,0]+=(h+1e-14)*repair
    return d,h

def max_step(v,h,cap):
    """Largest step in [0,1] satisfying ||v+alpha h|| <= cap."""
    if np.linalg.norm(v+h)<=cap:return 1.
    a=h@h;b=2*(v@h);c=v@v-cap*cap
    if a==0:return 0.
    c=min(c,0.) # current was feasible up to roundoff
    disc=max(0.,b*b-4*a*c)
    if b>=0:
        den=b+np.sqrt(disc);root=-2*c/den if den>0 else 0.
    else:root=(-b+np.sqrt(disc))/(2*a)
    return float(np.clip(root,0,1))

def group_scale(gap,groups,floor=1e-5):
    """Relative squared violations per group, with a fixed absolute floor."""
    return {g:max(floor,float(np.sqrt(np.mean(np.maximum(gap[groups==g],0)**2)))) for g in GROUPS}

def weights(groups,scales,nt):
    w=np.zeros(len(groups))
    for g in GROUPS:
        i=groups==g;w[i]=1/(3*max(1,i.sum())*nt*scales[g]**2)
    return w[:,None]

def score(gap,w):return float(np.sum(w*np.maximum(gap,0)**2))

def diverse(gap,groups,nassets,per_group=12,bins=4,tol=1e-10):
    """Select at most one row per STATE per group, spread over time bins.

    Rows are state-major, asset-minor. Each of four time bins proposes
    a quota; unused quotas filled with worst remaining states. The
    selected group may have fewer than the budget if it is feasible.
    """
    nr,nt=gap.shape;rr=[];tt=[]
    for g in GROUPS:
        inds=np.flatnonzero(groups==g);z=gap[inds];ns=len(inds)//nassets
        if ns*nassets!=len(inds):raise ValueError('state/asset row ordering')
        zz=z.reshape(ns,nassets,nt);used=set();chosen=[]
        def take(t0,t1,m):
            a=zz[:,:,t0:t1].reshape(ns,-1);k=a.argmax(1);v=a[np.arange(ns),k]
            for st in np.argsort(-v,kind='stable'):
                if len(chosen)>=per_group or m<=0:break
                if st in used or v[st]<=tol:continue
                used.add(int(st));j=int(k[st]);chosen.append((inds[st*nassets+j//(t1-t0)],t0+j%(t1-t0)));m-=1
        for ts in np.array_split(np.arange(nt),bins):
            if len(ts):take(int(ts[0]),int(ts[-1])+1,max(1,per_group//bins))
        take(0,nt,per_group-len(chosen))
        rr.extend(r for r,t in chosen);tt.extend(t for r,t in chosen)
    return np.asarray(rr,int),np.asarray(tt,int)

def direction_gradient(gap,A,T,w,groups,nassets,mode,per_group):
    positive=np.maximum(gap,0)
    if mode=='full':
        return flat(A.T@(w*positive)@T),0,0
    rr,tt=diverse(gap,groups,nassets,per_group)
    if len(rr)==0:return np.zeros(A.shape[1]*T.shape[1]),0,0
    sel=np.zeros_like(gap)
    for g in GROUPS:
        use=groups[rr]==g
        if use.any():
            # Preserve total objective group weight when sampling rows.
            i=rr[use];j=tt[use];sel[i,j]=positive[i,j]*w[i,0]*((groups==g).sum()*T.shape[0]/use.sum())
    return flat(A.T@sel@T),len(rr),len(np.unique(tt))

def line_min(g0,g1,w):
    """Exact convex one-dimensional hinge-squared search (bisection)."""
    d=g1-g0
    def grad(s):return float(np.sum(w*np.maximum(g0+s*d,0)*d))
    if grad(0)>=0:return 0.
    if grad(1)<=0:return 1.
    l=0.;u=1.
    for _ in range(22):
        m=(l+u)/2
        if grad(m)<0:l=m
        else:u=m
    return (l+u)/2

def elastic_candidate(A,b,T,a,c0,X,groups,nassets,start,rounds=6,per_group=12,tol=1e-7,eta=1e6):
    """Sparse elastic dual: state-diverse, time-binned shape rows, price rows.
    Starts from price continuation for row selection but solves around
    unconstrained LS center. Row scaling is in whitened coefficient norm.
    Used as proposal only; sampled price repair and budget scaling follow.
    """
    nt=T.shape[0];r=A.shape[1];C=start.copy();active=set();n=0
    for _ in range(rounds):
        gap=b-A@(a[:,None]+C@T.T)
        rr,tt=diverse(gap,groups,nassets,per_group,tol=tol)
        ip=np.flatnonzero(groups==0);z=gap[ip];j=np.flatnonzero(z.ravel()>tol)
        if len(j):
            jj=j[np.argsort(z.ravel()[j],kind='stable')[-8:]]
            rr=np.r_[rr,ip[jj//nt]];tt=np.r_[tt,jj%nt]
        k=set((rr*nt+tt).tolist());old=len(active);active.update(k)
        if len(active)==old:break
        ix=np.array(sorted(active));ir,it=ix//nt,ix%nt
        G=(T[it,:,None]*A[ir,None,:]).reshape(len(ix),-1);H=G@X
        scale=np.maximum(la.norm(H,axis=1),1e-12);W=H/scale[:,None]
        z=(b[ir,it]-A[ir]@a-G@flat(c0))/scale
        M=W@W.T;M.flat[::len(M)+1]+=1/eta
        ans=minimize(lambda v:(.5*v@(M@v)-z@v,M@v-z),np.zeros(len(ix)),method='L-BFGS-B',jac=True,
             bounds=[(0,None)]*len(ix),options={'maxiter':180,'ftol':1e-13,'gtol':1e-10})
        vv=flat(c0)+X@(W.T@ans.x);n+=int(ans.nit)
        if np.isfinite(vv).all():C=matrix(vv,r)
        else:break
    return C,len(active),n

def local_recovery(mat,rhs,X,U,a,Ap,bp,A,b,T,repair,groups,nassets,budget,rounds=6,per_group=12,tol=1e-7,directions=('diverse','full')):
    """Price continuation + repaired shape proposals in exact local residual cap."""
    r=len(a);c0v=X@(U.T@rhs);c0=matrix(c0v,r)
    cp,info=separate(Ap,bp,T,a,c0v,X,np.zeros(len(Ap),int),tol=tol,rounds=7,per_group=8,elastic=1e6)
    cp,rep=price_repair(cp,a,Ap,bp,T,repair)
    v0=mat@flat(c0)-rhs;vp=mat@flat(cp)-rhs
    rp=float(la.norm(vp));cap=(1+budget)*rp+1e-14;radius=np.sqrt(max(0.,cap**2-(v0@v0)))
    gap0=b-A@(a[:,None]+cp@T.T);scales=group_scale(gap0,groups);w=weights(groups,scales,T.shape[0])
    init=score(gap0,w);c=cp.copy();g0=gap0.copy();value=init;vc=vp.copy()
    active=0;accept=0;nfull=0;ndiverse=0;ts=0;repair_total=rep;max_proposal_repair=0.
    elastic_prop=None;elastic_rows=0;elastic_iters=0;nelastic=0
    if 'elastic' in directions and budget>0:
        elastic_prop,elastic_rows,elastic_iters=elastic_candidate(A,b,T,a,c0,X,groups,nassets,cp,rounds,per_group,tol)
    for _ in range(rounds if budget>0 else 0):
        if value<=1e-14:break
        best=None
        for mode in directions:
            if mode=='elastic':
                if elastic_prop is None:continue
                proposal=elastic_prop.copy()
            else:
                grad,nrow,ntime=direction_gradient(g0,A,T,w,groups,nassets,mode,per_group)
                active+=nrow;ts+=ntime
                y=X.T@grad;norm=la.norm(y)
                if norm<=1e-25 or radius<=1e-15:continue
                # Linear minimizer in retained whitened residual ball.
                proposal=c0+matrix(X@(radius*y/norm),r)
            proposal,shift=price_repair(proposal,a,Ap,bp,T,repair)
            max_proposal_repair=max(max_proposal_repair,shift)
            vv=mat@flat(proposal)-rhs
            al=max_step(vp,vv-vp,cap)
            # The price-feasible cap-shrunk proposal is safe to blend
            # with the current price-feasible, cap-feasible iterate.
            proposal=cp+al*(proposal-cp);vv=vp+al*(vv-vp)
            g1=b-A@(a[:,None]+proposal@T.T)
            step=line_min(g0,g1,w);newgap=g0+step*(g1-g0);newval=score(newgap,w)
            if newval<value-1e-12*max(1.,value) and (best is None or newval<best[0]):
                best=(newval,c+step*(proposal-c),vc+step*(vv-vc),newgap,mode,shift)
        if best is None:break
        value,c,vc,g0,mode,shift=best;accept+=1;repair_total+=shift
        nfull+=mode=='full';ndiverse+=mode=='diverse';nelastic+=mode=='elastic'
    rv=float(la.norm(mat@flat(c)-rhs))
    if rv>cap+1e-10*max(1.,cap) or np.max(bp-Ap@(a[:,None]+c@T.T))>1e-9:
        # Fail closed to the same-trace price continuation; never silently
        # claim feasibility of a rejected update.
        c=cp;rv=rp;value=init;accept=0;nfull=0;ndiverse=0;nelastic=0;fallback=1
    else:fallback=0
    return c,cp,dict(local_price_residual=rp,local_residual=rv,local_cap=cap,
        local_budget=budget,local_ratio=rv/max(rp,1e-300),shape_initial_score=init,shape_final_score=value,
        accepted_updates=accept,accepted_full=nfull,accepted_diverse=ndiverse,accepted_elastic=nelastic,elastic_rows=elastic_rows,elastic_iterations=elastic_iters,active_rows=active+elastic_rows,
        time_bin_coverage_sum=ts,repair_shift=rep,max_proposal_repair=max_proposal_repair,local_fallback=fallback,
        price_active_rows=info['active_rows'],**{f'scale_{g}':scales[g] for g in GROUPS})

def solve11(V,L,w,initial,t,data,repair,*,budget=.25,rounds=6,per_group=12,nassets=1,
            p=6,mesh=None,Ffun=None,tol=1e-7,directions=('diverse','full')):
    """Continuous slab recovery with exact local sampled residual budgets."""
    mesh=mesh8('dyadic') if mesh is None else np.asarray(mesh);r=V.shape[1];t=np.asarray(t)
    sw=np.sqrt(w/len(w));Q,R=la.qr(np.column_stack([V,L])*sw[:,None],mode='economic');A,B=R[:,:r],R[:,r:]
    z,wt=roots_legendre(max(12,2*p+2));q=(z+1)/2;wt=wt/2;T,D=time_basis(q,p);TV,_=time_basis(np.array([1.]),p)
    TC,_=time_basis(DENSE,p);TA,_=time_basis(AUDIT,p)
    a=la.lstsq(V*sw[:,None],initial*sw,cond=1e-11)[0];out=np.empty((r,len(t)));der=np.empty_like(out)
    cache={};logs=[];traces=[];coeffs=[];price_coeffs=[];projected_sources=[];Af=data.A;groups=data.groups;Ap=data.Aprice;np0=len(Ap)
    for j,(l,h) in enumerate(zip(mesh[:-1],mesh[1:])):
        dt=h-l;key=round(dt,15)
        if key not in cache:
            mat=np.kron(np.sqrt(wt[:,None])*D/dt,A)+np.kron(np.sqrt(wt[:,None])*T,B)
            cache[key]=(mat,*factor(mat))
        mat,X,U,rank=cache[key];fq=0. if Ffun is None else Q.T@(sw[:,None]*Ffun(l+q*dt))
        rhs=(np.sqrt(wt[:,None])*(fq-B@a[:,None]).T).ravel();b=data.rhs(l+DENSE*dt)
        c,pc,info=local_recovery(mat,rhs,X,U,a,Ap,b[:np0],Af,b,TC,repair,groups,nassets,budget,rounds,per_group,tol,directions)
        gap=b-Af@(a[:,None]+c@TC.T);ba=data.rhs(l+AUDIT*dt);ga=ba-Af@(a[:,None]+c@TA.T)
        log=dict(slab=j,left=l,right=h,**info)
        for g in range(4):
            v=np.maximum(gap[groups==g],0);u=np.maximum(ga[groups==g],0)
            log.update({f'enforced_max_{g}':float(v.max(initial=0)),f'audit_max_{g}':float(u.max(initial=0)),
              f'enforced_fraction_{g}':float(np.mean(v>tol)),f'audit_fraction_{g}':float(np.mean(u>tol))})
        logs.append(log);traces.append(a.copy());coeffs.append(c.copy());price_coeffs.append(pc.copy());projected_sources.append(np.broadcast_to(fq,(A.shape[0],len(q))).copy())
        ix=(t>=l-1e-14)&((t<h-1e-14) if j<len(mesh)-2 else (t<=h+1e-14));tv,td=time_basis(np.clip((t[ix]-l)/dt,0,1),p)
        out[:,ix]=a[:,None]+c@tv.T;der[:,ix]=c@td.T/dt;a=a+(c@TV.T)[:,0]
    meta=dict(rank=r,unknowns=r*p*(len(mesh)-1),slabs=logs,trajectory=dict(mesh=mesh,trace=np.array(traces),coefficients=np.array(coeffs),price_continuations=np.array(price_coeffs),qr_value=A,qr_operator=B,qr_forcing=np.array(projected_sources)),
        guard_max_price=max(x['enforced_max_0'] for x in logs),guard_max_shape=max(x[f'enforced_max_{g}'] for x in logs for g in GROUPS),
        audit_max_price=max(x['audit_max_0'] for x in logs),audit_max_shape=max(x[f'audit_max_{g}'] for x in logs for g in GROUPS),
        price_infeasible_slabs=sum(x['enforced_max_0']>tol for x in logs),shape_infeasible_slabs=sum(max(x[f'enforced_max_{g}'] for g in GROUPS)>tol for x in logs),
        active_rows=sum(x['active_rows'] for x in logs),repair_sum=sum(x['repair_shift'] for x in logs),accepted_updates=sum(x['accepted_updates'] for x in logs),
        local_budget=budget,local_cap_failures=sum(x['local_residual']>x['local_cap']+1e-10*max(1.,x['local_cap']) for x in logs),
        local_fallbacks=sum(x['local_fallback'] for x in logs),accepted_full=sum(x['accepted_full'] for x in logs),accepted_diverse=sum(x['accepted_diverse'] for x in logs),accepted_elastic=sum(x['accepted_elastic'] for x in logs),
        max_local_ratio=max(x['local_ratio'] for x in logs),local_score_ratio=sum(x['shape_final_score'] for x in logs)/max(sum(x['shape_initial_score'] for x in logs),1e-300))
    return out,der,meta
