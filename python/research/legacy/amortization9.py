"""Isolated price-query amortization study of the constrained 8D F5 model.
Preserve fitted bank coefficients and time coefficients for reuse.
All query sets are nested Sobol prefixes. Compare reference accuracy on
n<=256 with existing independent Stage 8 price arrays, no training labels.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import time,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from models import Model,states
from sampling5 import sample
from run_stage7 import bank,timed
from layer8 import short_features
from enrich6 import repeated,compress,SHIFTS
from maxlift9 import source_actions
from lift8 import LocalLift
from stable9 import solve9,augment_constant
from bounds9 import bounds
from recovery8 import mesh8
from run_stage6 import TALL,evaluate,write_csv
from collective7 import conditional_collective

def main():
    p=Model('F5',8);seed=42;out=Path('stage9_results/amortization');out.mkdir(exist_ok=True)
    cfg=SimpleNamespace(switch_pool='dual',switch_order=32,switch_factors=8)
    def raw(x):
        V,L,_=bank(p,x,cfg);A,B,_=short_features(p,x)
        return np.column_stack((V,A,np.ones(len(x)))),np.column_stack((L,B,np.full(len(x),p.r)))
    st=time.perf_counter()
    x=states(8,4096,seed);xs=states(8,128,seed+200000);xc,_=sample(p,512,seed+400000,'interface')
    V,L=raw(x);Vs,Ls=raw(xs);Vc,Lc=raw(xc);w=np.ones(len(x));h=p.payoff(x);hs=p.payoff(xs)
    B,_=repeated(V[:,:-1],L[:,:-1],w,h,Vs[:,:-1],Ls[:,:-1],hs,tuple(np.r_[SHIFTS,4096.,16384.]),3)
    lift=LocalLift(p,x);ls=LocalLift(p,xs);lc=LocalLift(p,xc)
    F,_=source_actions(V[:,:-1],L[:,:-1],w,lift,Vs[:,:-1],Ls[:,:-1],ls)
    C0=compress(V[:,:-1],L[:,:-1],w,36,np.column_stack((B,F)));C,repair=augment_constant(V,L,w,C0,p.r)
    mesh=mesh8('dyadic');tg=np.unique(np.r_[0.,(mesh[:-1,None]+np.diff(mesh)[:,None]*np.array([.25,.5,.75,1.])).ravel()]);tt=np.unique(np.r_[TALL,tg])
    zall,dzall,meta=solve9(V@C,L@C,w,np.zeros(len(x)),tt,mesh=mesh,Ffun=lambda t:-lift.fields(t)[1],
                  guard=Vc@C,boundsfun=lambda t:bounds(p,xc,t),ellfun=lambda t:lc.fields(t)[0],mode='lower',repair=repair)
    offline=time.perf_counter()-st
    j=np.searchsorted(tt,TALL);z=zall[:,j];dz=dzall[:,j]
    jg=np.searchsorted(tt,tg);gp=Vc@C@zall[:,jg]+lc.fields(tg)[0];lo,hi=bounds(p,xc,tg)
    np.savez_compressed(out/'guard_audit.npz',x=xc,t=tg,pred=gp,lo=lo,hi=hi)
    print('independent recomputation of enforced lower violation',float(np.maximum(lo-gp,0).max()),flush=True)
    np.savez_compressed(out/'fitted_coefficients.npz',C=C,Z=z,DZ=dz,t=TALL,rank=C.shape[1],seed=seed)
    print('offline',offline,'guard max',meta['guard_max_violation'],flush=True)
    ref=np.load('stage8_results/lift/F5_d8_42.npz');X=states(8,1024,seed+100000)
    assert np.array_equal(X[:256],ref['x'])
    rows=[]
    for n in (16,64,256,1024):
        xx=X[:n]
        funcs=[('BRACE_lower37',lambda:raw(xx)[0]@C@z+LocalLift(p,xx).fields(TALL)[0],offline,3)]
        for paths in (4096,16384):
            funcs.append((f'collective_{paths}x2',lambda paths=paths:np.column_stack([conditional_collective(p,xx,t,paths,2,seed+800000)[0] for t in TALL]),0.,2))
        for name,f,off,reps in funcs:
            times=[];ys=[]
            for j in range(reps):
                val,sec=timed(f);times.append(sec);ys.append(val)
            med=float(np.median(times));row=dict(case='F5',d=8,seed=42,method=name,queries=n,times=len(TALL),offline_seconds=off,
                     online_seconds=med,total_seconds=off+med,repeats=reps,repeat_seconds=json.dumps(times),per_query_seconds=med/n)
            if n<=256:row.update(evaluate(ref['Y'][:n],ref['U'][:n],ys[0]))
            rows.append(row);print(n,name,'online',med,'total',off+med,flush=True)
            np.savez_compressed(out/f'{name}_{n}.npz',x=xx,t=TALL,pred=ys[0])
            write_csv(out/'records.csv',rows)
    (out/'settings.json').write_text(json.dumps(dict(seed=seed,points=4096,guards=512,queries=[16,64,256,1024],
          training_guard_max_violation=meta['guard_max_violation'],ref='Stage 8 on prefix up to 256',threads=1,
          repeats_BRACE=3,repeats_direct=2),indent=2))
if __name__=='__main__':main()
