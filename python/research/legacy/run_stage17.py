"""Frozen-method resolution experiments; no reference price enters basis or recovery."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse, json, time
from pathlib import Path
import numpy as np
from scipy import linalg as la
from models import Model,states
from run_stage13 import grids,make_lift,lift_values,project_metrics,interface
from run_stage14 import source_full
from run_stage15 import raw_labels,basis15,FULL,free_trajectory
from run_stage11 import aset
from verify_results11 import raw
from enrich6 import repeated,compress,SHIFTS
from maxlift9 import source_actions
from stable9 import augment_constant
from paper1_core import svd_basis,time_basis
from graph13 import GAMMA
from recover12 import Recovery12
from recovery8 import mesh8
from sampling5 import sample
from stress9 import stress_states
from audit_trajectory10 import eval_trajectory
from bounds9 import metrics
from run_stage6 import TALL,timed,write_csv,rms
from source12 import CachedSource12,plan_edges

PROTOCOL=json.loads(Path('protocol17.json').read_text())
def graded_mesh(n):
    assert n in (15,30,60,120)
    edge=np.r_[0.,2.**np.arange(-14,1)]
    return np.r_[np.concatenate([np.linspace(a,b,n//15+1)[:-1] for a,b in zip(edge[:-1],edge[1:])]),1.]

def action_union(P,X,V,L,Xs,Vs,Ls,ix):
    nv=V.shape[1]-2*len(ix)-1;v,l=V[:,:nv],L[:,:nv];vs,ls=Vs[:,:nv],Ls[:,:nv];w=np.ones(len(X))
    a,_=repeated(v,l,w,P.payoff(X),vs,ls,P.payoff(Xs),tuple(np.r_[SHIFTS,4096.,16384.]),3)
    b,_=source_actions(v,l,w,make_lift(P,X,True),vs,ls,make_lift(P,Xs,True),powers=2)
    return np.column_stack([a,b])
def compressed(P,V,L,ix,union,cap):
    nv=union.shape[0];v,l=V[:,:nv],L[:,:nv];w=np.ones(len(V))
    C=compress(v,l,w,cap,union)
    C,_=augment_constant(V[:,:nv+1],L[:,:nv+1],w,C,P.r)
    B=la.block_diag(C,np.eye(2*len(ix)))
    return B@svd_basis(V@B,L@B,w,B.shape[1],GAMMA,1e-12)

# Each of the five archived fixed blocks is nested; doubled law uses an
# independent replica with precisely the same counts (not cherry-picked).
LENS=(512,128,128,128,128)
def selected_indices(n, maxpay=False, transport=False):
    # Preserve all proposal strata, not merely the top-level blocks.
    # Interface rows are ordered as ordinary, four scales, and (F4) ties.
    # F4 narrow is half near strike and half in-the-money.
    if n==2048:return np.arange(2048)
    iface=[64]+([8]*4+[32] if maxpay else [16]*4)
    narrow=[64,64] if maxpay else [128]
    lens=[512]+iface+narrow+([256] if transport else iface+narrow)
    assert sum(lens)==1024 and all(k*n%1024==0 for k in lens)
    return np.concatenate([np.arange(a,a+k*n//1024) for a,k in zip(np.cumsum([0]+lens[:-1]),lens)])
def fixed_extra(P,seed):
    return np.vstack([states(P.d,512,seed+1700000),interface(P,128,seed+1710000),stress_states(P,128,seed+1720000),interface(P,128,seed+1730000),stress_states(P,128,seed+1740000)])

def variants(P):
    v=[('baseline',36,1024,60,6,'fixed')]
    v += [(f'cap{k}',k,1024,60,6,'fixed') for k in (12,24)]
    v += [(f'rows{n}',36,n,60,6,'fixed') for n in (256,512,2048)]
    v += [(f'slabs{n}',36,1024,n,6,'fixed') for n in (15,30,120)]
    v += [(f'degree{p}',36,1024,60,p,'fixed') for p in (3,9)]
    if P.case=='F5' and P.d==100:v += [(f'transport{n}',36,n,60,6,'transport') for n in (256,512,1024,2048)]
    return v

def study(P,seed,group):
    stem=f'{group}_{P.case}_d{P.d}_{seed}';out=Path('stage17_results/records')
    old=Path('stage15_results')/group/f'{P.case}_d{P.d}_{seed}'
    ref=old.with_name(old.name+'_reference.npz')
    if not ref.exists():
        ref=Path('stage14_results')/('regression' if group=='regression' else 'main')/ref.name
    ix=aset(P);t0=time.perf_counter()
    with np.load(old.with_name(old.name+'_fit.npz')) as f:
        X=f['fixed_x'];Carch=f['fixed_full_C'];stored_transport=f['transport_x'] if 'transport_x' in f else None
    (V,L),banktime=timed(raw,P,X,ix)
    xs=states(P.d,128,seed+1330000);(Vs,Ls),sel_time=timed(raw,P,xs,ix)
    A,act_time=timed(action_union,P,X,V,L,xs,Vs,Ls,ix)
    bases={};bsec={}
    for cap in (12,24,36):bases[cap],bsec[cap]=timed(compressed,P,V,L,ix,A,cap)
    # SVD signs can differ across BLAS; use stored price replay below.
    assert bases[36].shape==Carch.shape
    x2=fixed_extra(P,seed);(v2,l2),ext_time=timed(raw,P,x2,ix)
    designs={'fixed':(np.vstack((X,x2)),np.vstack((V,v2)),np.vstack((L,l2)))}
    trsec=0.
    if stored_transport is not None and P.d==100:
        tail2=sample(P,256,seed+1750000,'transport')[0]
        tail=np.vstack((stored_transport[768:],tail2))
        (vt,lt),trsec=timed(raw,P,tail,ix)
        designs['transport']=(np.vstack((X[:768],tail[:256],x2[:768],tail[256:])),np.vstack((V[:768],vt[:256],v2[:768],vt[256:])),np.vstack((L[:768],lt[:256],l2[:768],lt[256:])))
    xx=grids(P,seed);ev={}
    for law,x in xx.items():
        vv,ll=raw(P,x,ix);ell,R=make_lift(P,x).fields(TALL);ev[law]=(vv,ll,ell,R)
    ta=np.unique(np.r_[10.**np.linspace(-5.3,-.03,24),np.linspace(.017,.993,24)])
    audit={}
    for law,x in [('ordinary',states(P.d,64,seed+1760000)),('transported',sample(P,64,seed+1770000,'transport')[0])]:
        vv,ll=raw(P,x,ix);R=make_lift(P,x).fields(ta)[1];audit[law]=(vv,ll,R)
    # Source is fixed for a spatial design; use exact same cached F4 recipe
    # at all time grids, no extra interpolation adaptation for each fit.
    source={};srctime={};cache={}
    for law,(x,v,l) in designs.items():
        st=time.perf_counter()
        if P.case=='F4':
            edges,_=plan_edges(make_lift(P,interface(P,32,seed+1400000)),5)
            fn=CachedSource12(make_lift(P,x),edges,5)
        else:
            lift=make_lift(P,x);fn=lambda tt, lift=lift:-lift.fields(tt)[1]
        source[law]=fn;srctime[law]=time.perf_counter()-st
    preds={};coeff={};diag={};rows=[]
    for name,cap,n,J,p,law in variants(P):
        ids=selected_indices(n,P.case=='F4',law=='transport'); x,v,l=designs[law];C=bases[cap];mesh=graded_mesh(J)
        sol,facsec=timed(Recovery12,v[ids]@C,l[ids]@C,np.ones(n),mesh,p)
        key=(law,J,p)
        if key not in cache:
            tt=(mesh[:-1,None]+np.diff(mesh)[:,None]*sol.q).ravel()
            ff,s=timed(source[law],tt)
            cache[key]=(ff.reshape(len(x),J,len(sol.q)).transpose(1,0,2).copy(),s)
        full,s=cache[key];st=time.perf_counter()
        force=np.array([sol.Q.T@(sol.sw[:,None]*ff[ids]) for ff in full])
        tr,co=free_trajectory(sol,force);solvesec=time.perf_counter()-st
        z,dz=eval_trajectory(mesh,tr,co,TALL)
        zz,dd=eval_trajectory(mesh,tr,co,ta)
        max_cont=np.max(np.abs(tr[1:]-(tr[:-1]+co[:-1]@time_basis(np.array([1.]),p)[0][0])),initial=0)
        assert max_cont<1e-10 and np.max(abs(tr[0]))==0
        coeff.update({name+'_trace':tr,name+'_coefficients':co,name+'_mesh':mesh})
        if name in ('baseline','cap12','cap24'):coeff[name+'_C']=C
        for elaw,(vv,ll,ell,R) in ev.items():
            phi=vv@C;y=ell+phi@z;res=phi@dz+(ll@C)@z+R
            preds[elaw+'__'+name]=y;diag[(elaw,name)]=(phi,res)
        rr={k+'_probe_residual':rms((vv@C)@dd+(ll@C)@zz+R) for k,(vv,ll,R) in audit.items()}
        rows.append(dict(group=group,case=P.case,d=P.d,seed=seed,variant=name,action_cap=cap,rank=C.shape[1],rows=n,slabs=J,degree=p,design=law,max_continuity_defect=max_cont,bank_seconds=banktime,action_seconds=act_time,compression_seconds=bsec[cap],factor_seconds=facsec,recovery_seconds=solvesec,source_shared_seconds=srctime[law]+s,selection_seconds=sel_time,extra_bank_seconds=ext_time,transport_bank_seconds=trsec,**rr))
        print(stem,name,'rank',C.shape[1],'elapsed',round(time.perf_counter()-t0,2),flush=True)
    # Freeze before reading any reference or archived prediction.
    np.savez_compressed(out/(stem+'_fit.npz'),assets=ix,**coeff)
    np.savez_compressed(out/(stem+'_pred.npz'),t=TALL,**{'x_'+k:v for k,v in xx.items()},**preds)
    with np.load(ref) as f,np.load(old.with_name(old.name+'_pred.npz')) as oldp:
        for row in rows:
            name=row['variant']
            for law,x in xx.items():
                y=preds[law+'__'+name];phi,R=diag[law,name];ell=ev[law][2]
                np.testing.assert_array_equal(x,oldp['x_'+law]);np.testing.assert_allclose(y[:,0],P.payoff(x),atol=1e-12)
                q=project_metrics(f[law+'_Y'],f[law+'_U'],y,ell,phi,R);q.update(metrics(P,x,TALL,y))
                if name=='baseline':np.testing.assert_allclose(y,oldp[law+'__fixed_full'],rtol=2e-6,atol=2e-7)
                if name=='transport1024':np.testing.assert_allclose(y,oldp[law+'__fixed_transport'],rtol=2e-6,atol=2e-7)
                row.update({(k if law=='fixed' else 'narrow_'+k):v for k,v in q.items()})
    write_csv(out/(stem+'.csv'),rows)
    print('DONE',stem,len(rows),round(time.perf_counter()-t0,2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('group');p.add_argument('case');p.add_argument('seed',type=int);a=p.parse_args()
    case,d=a.case.split(':');study(Model(case,int(d)),a.seed,a.group)
