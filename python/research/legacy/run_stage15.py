"""Predeclared component ablations, preserving exact payoff + Paper 1 recovery.

Run from package root. All new fits use payoff, generator and source only.
History used for matched retrospective designs; fresh seeds use new references.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import argparse, json, time
from pathlib import Path
import numpy as np
from scipy import linalg as la
from models import Model, states
from run_stage13 import grids, make_lift, lift_values, ref_grid, project_metrics
from run_stage14 import source_full
from run_stage11 import aset
from verify_results11 import raw, CFG
from run_stage7 import bank
from layer8 import short_features
from graph13 import basis as inherited_basis, GAMMA
from enrich6 import repeated, compress, SHIFTS
from maxlift9 import source_actions
from stable9 import augment_constant
from paper1_core import svd_basis
from recover13 import Recovery13
from recovery8 import mesh8
from sampling5 import sample
from design14 import design14
from audit_trajectory10 import eval_trajectory
from bounds9 import metrics
from run_stage6 import TALL, timed, write_csv, evaluate
from collective7 import conditional_collective
from pathlib import Path

PROTOCOL=json.loads(Path(__file__).with_name('protocol15.json').read_text())
FULL=dict(pay=3,source=2,anchors=True,no5=False)
CONFIG={
 'fixed_full':FULL,'fixed_no5':{**FULL,'no5':True},
 'fixed_shallow':{**FULL,'pay':1,'source':1},
 'fixed_source':{**FULL,'pay':0},'fixed_payoff':{**FULL,'source':0},
 'fixed_noanchors':{**FULL,'anchors':False},
 'fixed_lean':{**FULL,'pay':1,'source':1,'anchors':False},
 'adaptive_full':FULL}
def raw_labels(P,x):
    _,_,a=bank(P,x[:1],CFG);_,_,b=short_features(P,x[:1])
    return a+b

def basis15(P,X,V,L,Xs,Vs,Ls,nassets,labels,config):
    """Same graph action span/compression as Stage14; precise removals.
    Pad omitted coordinate rows with zeros to retain a common evaluator."""
    nv=V.shape[1]-2*nassets-1
    assert nv==len(labels)
    keep=np.array([not(config['no5'] and name.startswith('cumulant5(')) for name in labels])
    ids=np.flatnonzero(keep);v,l=V[:,ids],L[:,ids];vs,ls=Vs[:,ids],Ls[:,ids]
    w=np.ones(len(V));cols=[]
    if config['pay']:
        a,_=repeated(v,l,w,P.payoff(X),vs,ls,P.payoff(Xs),tuple(np.r_[SHIFTS,4096.,16384.]),config['pay'])
        cols.append(a)
    if config['source']:
        b,_=source_actions(v,l,w,make_lift(P,X,True),vs,ls,make_lift(P,Xs,True),powers=config['source'])
        cols.append(b)
    C0=compress(v,l,w,36,np.column_stack(cols))
    ic=np.r_[ids,nv];ca,_=augment_constant(V[:,ic],L[:,ic],w,C0,P.r)
    if config['anchors']:
        B=la.block_diag(ca,np.eye(2*nassets));ic=np.r_[ic,np.arange(nv+1,V.shape[1])]
    else: B=ca
    B=B@svd_basis(V[:,ic]@B,L[:,ic]@B,w,B.shape[1],GAMMA,1e-12)
    C=np.zeros((V.shape[1],B.shape[1]));C[ic]=B
    return C,dict(raw_columns_used=len(ic),fifth_columns_omitted=int((~keep).sum()),
        payoff_actions=8*config['pay'],source_actions=7*config['source'],asset_anchors=2*nassets if config['anchors'] else 0)

def free_trajectory(sol,forcing):
    """Inherited unconstrained QR/SVD update, without unrelated price guard."""
    a=np.zeros(sol.r);tr=[];cs=[]
    for j,dt in enumerate(np.diff(sol.mesh)):
        X,U,_=sol.cache[round(dt,15)]
        rhs=(np.sqrt(sol.wt[:,None])*(forcing[j]-sol.B@a[:,None]).T).ravel()
        c=(X@(U.T@rhs)).reshape(sol.p,sol.r).T
        tr.append(a.copy());cs.append(c.copy());a=a+c@sol.end
    return np.array(tr),np.array(cs)

def study(P,seed,group,out):
    stem=f'{P.case}_d{P.d}_{seed}'; start=time.perf_counter()
    ix=aset(P);mesh=mesh8('dyadic');new=group=='confirmation'
    prior=Path('stage14_results')/('regression' if group=='regression' else 'main')
    if new:
        des,_,_,_,_,_=design14(P,seed,ix)
    else:
        with np.load(prior/(stem+'_fit.npz')) as f:
            np.testing.assert_array_equal(mesh,f['mesh']);np.testing.assert_array_equal(ix,f['assets'])
            x=f['fixed_x'];g=f['fixed_groups'];(V,L),s=timed(raw,P,x,ix)
            des={'fixed':(x,V,L,g,s)}
    xs=states(P.d,128,seed+1330000);(Vs,Ls),xssec=timed(raw,P,xs,ix)
    labels=raw_labels(P,xs);methods=PROTOCOL[group+'_methods']
    methods=[m for m in methods if m!='fixed_no5' or P.case in ('F3','F5')]
    if any(m.endswith('transport') for m in methods):
        x=des['fixed'][0];xt,samp=timed(lambda:sample(P,256,seed+1335000,'transport')[0]);(vt,lt),s=timed(raw,P,xt,ix)
        X,V,L,g,c=des['fixed'];des['transport']=(np.vstack((X[:768],xt)),np.vstack((V[:768],vt)),np.vstack((L[:768],lt)),np.r_[g[:768],np.full(256,3)],s+samp)
    data={'mesh':mesh,'assets':ix,**{k+'_x':v[0] for k,v in des.items() if k!='uniform'},**{k+'_groups':v[3] for k,v in des.items() if k!='uniform'}}
    xx=grids(P,seed);vv={};ll={};ell={};liftR={};on={}
    for law,x in xx.items():
        (vv[law],ll[law]),s=timed(raw,P,x,ix);ell[law],e=timed(lift_values,P,x,TALL);on[law]=s+e
        liftR[law]=make_lift(P,x).fields(TALL)[1]
    pred={};phi={};res={};rows=[];bases={};sources={}
    for m in methods:
        bk=m.removesuffix('_transport')+'_full' if m.endswith('_transport') else m
        blaw='adaptive' if bk.startswith('adaptive') else 'fixed'
        tlaw='transport' if m.endswith('_transport') else blaw
        X,V,L,g,cost=des[tlaw]
        if bk not in bases:
            xb,vb,lb,_,bcost=des[blaw]
            (C,counts),bs=timed(basis15,P,xb,vb,lb,xs,Vs,Ls,len(ix),labels,CONFIG[bk])
            bases[bk]=(C,counts,bs,bcost)
        C,counts,bs,bcost=bases[bk]
        sol,fs=timed(Recovery13,V@C,L@C,mesh,g)
        if tlaw not in sources:
            (F,audit,_),fsec=timed(source_full,P,X,seed,sol);sources[tlaw]=(F,audit,fsec)
        F,audit,fsec=sources[tlaw]
        pr,ps=timed(lambda:np.array([sol.Q.T@(sol.sw[:,None]*f) for f in F]))
        (tr,co),rs=timed(free_trajectory,sol,pr)
        data.update({m+'_C':C,m+'_trace':tr,m+'_coefficients':co})
        (z,dz),ev=timed(eval_trajectory,mesh,tr,co,TALL)
        for law in xx:
            ph=vv[law]@C;phi[law,m]=ph;pred[law+'__'+m]=ell[law]+ph@z
            res[law,m]=ph@dz+(ll[law]@C)@z+liftR[law]
        _,e=timed(lambda:ell['fixed']+(vv['fixed']@C)@z)
        # Full raw dictionary charged even if k5 dropped. No guard/calibration.
        offline=bcost+(cost if tlaw=='transport' else 0)+xssec+bs+fs+fsec+ps+rs
        rows.append(dict(method=m,basis_design=blaw,test_design=tlaw,rank=C.shape[1],training_points=len(X),
            candidate_rows=(1792 if blaw=='adaptive' else 1024)+(256 if tlaw=='transport' else 0),
            bank_seconds=bcost+(cost if tlaw=='transport' else 0),selection_bank_seconds=xssec,
            basis_seconds=bs,source_seconds=fsec+ps,factor_seconds=fs,recovery_seconds=rs,
            offline_seconds=offline,online_seconds=on['fixed']+e+ev,total_seconds=offline+on['fixed']+e+ev,
            **counts,**audit))
        print(stem,m,C.shape[1],round(time.perf_counter()-start,1),flush=True)
    direct=[]
    if new:
        for power in (10,12,14):
            p,s=timed(lambda:np.column_stack([conditional_collective(P,xx['fixed'],t,2**power,4,seed+1410000)[0] for t in TALL]))
            dm=f'direct_rqmc_{power}x4';pred['fixed__'+dm]=p
            direct.append(dict(method=dm,offline_seconds=0.,online_seconds=s,total_seconds=s,paths=2**power,reps=4))
    # Freeze new predictions before touching any reference prices.
    np.savez_compressed(out/(stem+'_fit.npz'),**data)
    np.savez_compressed(out/(stem+'_pred.npz'),t=TALL,**{'x_'+k:v for k,v in xx.items()},**pred)
    print(stem,'predictions frozen',flush=True)
    ref={}
    if new:
        for law,x in xx.items():ref[law]=ref_grid(P,x,seed+1420000,16)
        np.savez_compressed(out/(stem+'_reference.npz'),t=TALL,**{f'{k}_{a}':v[i] for k,v in ref.items() for i,a in enumerate(('Y','U'))})
    else:
        with np.load(prior/(stem+'_reference.npz')) as f:
            np.testing.assert_array_equal(TALL,f['t'])
            ref={k:(f[k+'_Y'],f[k+'_U']) for k in xx}
        with np.load(prior/(stem+'_pred.npz')) as p:
            for law,x in xx.items():
                np.testing.assert_array_equal(x,p['x_'+law])
                # Compare free baseline price surface with inherited baseline,
                # not basis coordinates (SVD rotation/signs immaterial).
                diff=float(np.max(abs(pred[law+'__fixed_full']-p[law+'__fixed_free'])))
                print(stem,law,'baseline replay max absolute delta',diff,flush=True)
                for r in rows:r[law+'_baseline_replay_max']=diff
                np.testing.assert_allclose(pred[law+'__fixed_full'],p[law+'__fixed_free'],atol=2e-7,rtol=2e-6)
    for r in rows:
        m=r['method']
        for law in xx:
            q=project_metrics(*ref[law],pred[law+'__'+m],ell[law],phi[law,m],res[law,m])
            q.update(metrics(P,xx[law],TALL,pred[law+'__'+m]))
            r.update({k if law=='fixed' else 'narrow_'+k:v for k,v in q.items()})
    for r in direct:r.update(evaluate(*ref['fixed'],pred['fixed__'+r['method']]))
    for k,rs in [('records',rows),('direct',direct)]:
        write_csv(out/(stem+'_'+k+'.csv'),[dict(case=P.case,d=P.d,seed=seed,group=group,**r) for r in rs])
    print(stem,'DONE',round(time.perf_counter()-start,1),[(r['method'],f"{r['relative_rms']:.3g}") for r in rows],flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('group',choices=['primary','regression','confirmation']);p.add_argument('case');p.add_argument('seed',type=int);a=p.parse_args()
    case,d=a.case.split(':');out=Path('stage15_results')/a.group;out.mkdir(parents=True,exist_ok=True)
    study(Model(case,int(d)),a.seed,a.group,out)
if __name__=='__main__':main()
