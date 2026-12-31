"""Refine F3/F5 price truth using the independent collective conditional
Gaussian direction. Existing prediction arrays are immutable. Reconstruct
only the deterministic validation trial spaces for refined projection/gap.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,csv,json,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from models import Model,states,TIMES
from run_stage7 import bank,GRID7,SHIFTS,TALL,timed
from enrich6 import repeated,compress
from paper1_core import svd_basis
from collective7 import conditional_collective
from run_stage6 import evaluate,write_csv,rms

def rebuild(P,seed,cfg,xv,rows):
    x=states(P.d,cfg.points,seed);xs=states(P.d,cfg.selection,seed+200000)
    V,L,_=bank(P,x,cfg);Vs,Ls,_=bank(P,xs,cfg);Vv,Lv,_=bank(P,xv,cfg)
    w=np.ones(len(x));h=P.payoff(x);hs=P.payoff(xs)
    B,_=repeated(V,L,w,h,Vs,Ls,hs,SHIFTS,3)
    W,_=repeated(V,L,w,h,Vs,Ls,hs,GRID7,4)
    C={'actions18':compress(V,L,w,18,B),'expanded_full':compress(V,L,w,96),'raw_matched18':compress(V,L,w,18)}
    for cap in (18,24):
        C[f'dense_equilibrated{cap}']=compress(V,L,w,cap,W)
        C[f'dense_POD{cap}']=W@svd_basis(V@W,L@W,w,cap,.03,1e-10,normalize=False)
    chosen=next(r['selected_from'] for r in rows if r['method']=='residual_selected18')
    C['residual_selected18']=C[chosen]
    return {m:Vv@c for m,c in C.items()}

def main():
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--refpower',type=int,default=15);p.add_argument('--reps',type=int,default=8)
    p.add_argument('--direct-powers',nargs='+',type=int,default=[10,12,14]);p.add_argument('--seeds',nargs='+',type=int)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    cfg=SimpleNamespace(**json.loads((a.input/'settings.json').read_text()))
    (a.output/'settings.json').write_text(json.dumps(vars(a),default=str,indent=2))
    with (a.input/'records.csv').open() as f:records=list(csv.DictReader(f))
    results=[];audit=[]
    for path in sorted(a.input.glob('F[35]_d*_*.npz')):
        case,ds,corr,seed=path.stem.split('_');d=int(ds[1:]);seed=int(seed);P=Model(case,d,corr)
        if a.seeds and seed not in a.seeds:continue
        rows=[r for r in records if r['case']==case and int(r['d'])==d and int(r['seed'])==seed]
        with np.load(path) as f:
            xv=f['x'];t=f['t'];preds={k:f[k] for k in f.files if k not in ('x','t','Y','U')}
        np.testing.assert_array_equal(t,TALL)
        spaces=rebuild(P,seed,cfg,xv,rows)
        for power in a.direct_powers:
            name=f'collective_RQMC_{2**power}x2'
            pred,sec=timed(lambda:np.column_stack([conditional_collective(P,xv,tm,2**power,2,seed+987000)[0] for tm in t]))
            preds[name]=pred
            rows.append(dict(case=case,d=d,correlation=corr,seed=seed,method=name,validation=len(xv),offline_seconds=0,online_seconds=sec,total_seconds=sec))
        # All predictions/validation spaces fixed before either reference is read.
        (Y,U),ref_sec=timed(lambda:tuple(np.column_stack(v) for v in zip(*(conditional_collective(P,xv,tm,2**a.refpower,a.reps,977001) for tm in t))))
        with np.load(path) as f:old=f['Y'];oldU=f['U']
        j=np.searchsorted(t,TIMES[1:]);den=rms(Y[:,j]);od=rms(old[:,j])
        audit.append(dict(case=case,d=d,seed=seed,correlation=corr,input=a.input.name,
             original_uncertainty=rms(oldU[:,j])/od,collective_uncertainty=rms(U[:,j])/den,
             relative_reference_change=rms(Y[:,j]-old[:,j])/den,reference_seconds=ref_sec))
        for r in rows:
            name=r['method'];phi=spaces.get(name);pred=preds[name]
            metrics=evaluate(Y,U,pred,phi,np.zeros_like(pred) if phi is not None else None)
            if phi is not None:
                metrics['residual_rms']=float(r['residual_rms'])*od/den
            r.update(metrics,reference_kind=f'collective conditional RQMC {2**a.refpower}x{a.reps}',reference_seconds=ref_sec,status='ok')
            results.append(r)
        np.savez_compressed(a.output/path.name,x=xv,t=t,Y=Y,U=U,**preds)
        write_csv(a.output/'records.csv',results);write_csv(a.output/'reference_audit.csv',audit)
        print(case,d,corr,seed,'oldU',audit[-1]['original_uncertainty'],'newU',audit[-1]['collective_uncertainty'],'change',audit[-1]['relative_reference_change'],flush=True)
if __name__=='__main__':main()
