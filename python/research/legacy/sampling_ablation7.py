"""High-dimensional F5 strike-layer and transported-norm sampling ablation.
Same held-out validation law and fixed space-time recovery; no truth in
construction. New sampling methods are inherited unchanged from Stage 5.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,csv,json,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from models import Model,states
from sampling5 import sample
from grouped7 import grouped_bank
from enrich6 import repeated,compress,SHIFTS
from action7 import GRID7
from paper1_core import svd_basis
from recovery5 import solve
from run_stage7 import score_grid,score,timed
from run_stage6 import evaluate,TALL,write_csv

def main():
 p=argparse.ArgumentParser();p.add_argument('--input',type=Path,default=Path('stage7_results/refined_scale'));p.add_argument('--output',type=Path,default=Path('stage7_results/sampling'))
 p.add_argument('--dims',nargs='+',type=int,default=[100,50]);p.add_argument('--seeds',nargs='+',type=int,default=[42,142]);a=p.parse_args()
 a.output.mkdir(parents=True,exist_ok=True);(a.output/'settings.json').write_text(json.dumps(vars(a),default=str,indent=2))
 rows=[]
 qt,qw=score_grid();tt=np.unique(np.r_[TALL,qt]);jout=np.searchsorted(tt,TALL);jq=np.searchsorted(tt,qt)
 for d in a.dims:
  for seed in a.seeds:
   P=Model('F5',d);xv=states(d,64,seed+100000);xs=states(d,64,seed+200000)
   (VV,LL,_),evsec=timed(grouped_bank,P,xv);(VS,LS,_),selsec=timed(grouped_bank,P,xs);hs=P.payoff(xs)
   methods=[]
   for kind in ('interface','transport'):
    (x,w),sample_sec=timed(sample,P,2048,seed,kind);h=P.payoff(x)
    (V,L,_),train=timed(grouped_bank,P,x)
    (B,_),a6=timed(repeated,V,L,w,h,VS,LS,hs,SHIFTS,3)
    (W,_),a7=timed(repeated,V,L,w,h,VS,LS,hs,GRID7,4)
    for m,make,act in [('actions18',lambda:compress(V,L,w,18,B),a6),
                       ('dense_POD18',lambda:W@svd_basis(V@W,L@W,w,18,.03,1e-10,normalize=False),a7),
                       ('expanded_full',lambda:compress(V,L,w,96),0.)]:
     C,ct=timed(make);st=time.perf_counter()
     Z,DZ,meta=solve(V@C,L@C,w,h,tt,6,64)
     eta,_,_=score(VS@C,LS@C,Z,DZ,hs,jq,qw);rec=time.perf_counter()-st
     st=time.perf_counter();phi=VV@C;pred=phi@Z[:,jout];res=phi@DZ[:,jout]+LL@C@Z[:,jout];ev=time.perf_counter()-st
     offline=sample_sec+train+selsec+act+ct+rec;online=evsec+ev
     row=dict(case='F5',d=d,correlation='equicorrelation',seed=seed,method=f'{kind}_{m}',sampler=kind,rank=C.shape[1],raw_bank=V.shape[1],
              points=len(x),selection=len(xs),validation=len(xv),selection_score=eta,active_training_fraction=np.mean(h>0),
              effective_sample_fraction=np.mean(w)**2/np.mean(w*w),offline_seconds=offline,online_seconds=online,total_seconds=offline+online)
     methods.append((row,pred,phi,res))
   # Wait only for the independent fine-reference file; no fitting afterward.
   path=a.input/f'F5_d{d}_equicorrelation_{seed}.npz'
   while not path.exists():time.sleep(2)
   with np.load(path) as f:
    np.testing.assert_array_equal(xv,f['x']);Y=f['Y'];U=f['U']
   preds={}
   for r,pred,phi,res in methods:
    r.update(evaluate(Y,U,pred,phi,res));r['reference_kind']='refined collective RQMC 32768x8';r['status']='ok'
    rows.append(r);preds[r['method']]=pred;print(d,seed,r['method'],r['relative_rms'],r['total_seconds'],flush=True)
   np.savez_compressed(a.output/path.name,x=xv,t=TALL,Y=Y,U=U,**preds)
   write_csv(a.output/'records.csv',rows)
if __name__=='__main__':main()
