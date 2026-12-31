"""Isolated, matched-price accuracy/cost ladder (F5, 8D).
Run AFTER all other experiments terminate. Fit timing is from an isolated
run of run_stage10 with the same three seeds. Price-only online inference
reuses coefficients. Each competing method returns the same state/time
matrix and has its own setup included. Same frozen reference and primary
error, no timing at matched accuracy where none was observed.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import time,csv,json
from pathlib import Path
import numpy as np
from numpy.testing import assert_allclose
from models import Model
from run_stage6 import evaluate,write_csv,TALL
from collective7 import conditional_collective
from lift8 import LocalLift
from blend10 import raw_values,read,load,weight,mix,PRICE,SHAPE,BLEND
from run_stage7 import timed
THRESHOLDS=[1e-3,3e-4,1.5e-4,1e-4,5e-5,1e-5]
POWERS=[7,8,9,10,11,12,13,14]
METHODS=['stage9_lower','anchor_unconstrained',PRICE,'shape_coarse',SHAPE,BLEND]
def frontier(rows):
    results=[]
    for seed in sorted(set(r['seed'] for r in rows)):
        for eps in THRESHOLDS:
            for family in ('BRACE','collective'):
                c=[r for r in rows if r['seed']==seed and r['family']==family and float(r['relative_rms'])<=eps]
                for metric in ('total_seconds','online_seconds'):
                    best=min(c,key=lambda r:r[metric]) if c else None
                    results.append(dict(seed=seed,tolerance=eps,family=family,cost_metric=metric,
                        observed_feasible=len(c),method=best['method'] if best else '',seconds=best[metric] if best else '',relative_rms=best['relative_rms'] if best else ''))
    return results
def main():
    root=Path('stage10_results');fit=root/'isolated_fit';out=root/'cost';out.mkdir(exist_ok=True)
    rows=[];P=Model('F5',8)
    for seed in (42,142,242):
        ref=load(fit/f'F5_d8_{seed}.npz');coef=load(fit/f'coeff_F5_d8_{seed}.npz');x=ref['x'];Y,U=ref['Y'],ref['U'];assert len(x)==256
        records={r['method']:r for r in read(fit/'records.csv') if int(r['seed'])==seed}
        alpha=weight(float(records[PRICE]['independent_residual_score']),float(records[SHAPE]['independent_residual_score']))
        coef[BLEND+'_C']=coef[PRICE+'_C'];coef[BLEND+'_Z']=mix(coef[PRICE+'_Z'],coef[SHAPE+'_Z'],alpha)
        allpred={}
        for m in METHODS+[f'collective_{2**p}x2' for p in POWERS]:
            if m in METHODS:
                off=float(records[m]['offline_seconds']) if m!=BLEND else sum(float(records[k]['offline_seconds']) for k in (PRICE,SHAPE))
                C=coef[m+'_C'];Z=coef[m+'_Z']
                # Direct pricing bank evaluator with only one pass per query.
                # For baseline use the identical stage9 value column set,
                # do not charge unused anchors to stage9.
                if m=='stage9_lower':
                    from run_stage7 import bank
                    from layer8 import short_features
                    from types import SimpleNamespace
                    cfg=SimpleNamespace(switch_pool='dual',switch_order=32,switch_factors=8)
                    def f():
                        V=bank(P,x,cfg)[0];A=short_features(P,x)[0];v=np.column_stack((V,A,np.ones(len(x))))
                        return v@C[:v.shape[1]]@Z+LocalLift(P,x).fields(TALL)[0]
                else:
                    def f():return raw_values(P,x,coef['assets'])@C@Z+LocalLift(P,x).fields(TALL)[0]
                family='BRACE';paths=0;reps=3
            else:
                paths=int(m.split('_')[1].split('x')[0]);off=0.;family='collective';reps=2
                def f():return np.column_stack([conditional_collective(P,x,t,paths,2,seed+800000)[0] for t in TALL])
            secs=[];pred=[]
            for j in range(reps):
                v,t=timed(f);secs.append(t);pred.append(v)
            assert_allclose(pred[0],pred[-1],atol=1e-13)
            if m in METHODS and m!=BLEND:assert_allclose(pred[0],ref[m],atol=1e-13)
            online=float(np.median(secs))
            row=dict(case='F5',d=8,seed=seed,method=m,family=family,paths_per_scramble=paths,scrambles=2 if paths else 0,
                states=len(x),times=len(TALL),repeats=reps,repeat_seconds=json.dumps(secs),offline_seconds=off,online_seconds=online,
                total_seconds=off+online,**evaluate(Y,U,pred[0]));rows.append(row);allpred[m]=pred[0]
            print(seed,m,'error',row['relative_rms'],'online',round(online,4),'total',round(off+online,4),flush=True)
            write_csv(out/'records.csv',rows)
        np.savez_compressed(out/f'F5_d8_{seed}.npz',x=x,t=TALL,Y=Y,U=U,**allpred)
    write_csv(out/'frontier.csv',frontier(rows))
    (out/'settings.json').write_text(json.dumps(dict(seeds=[42,142,242],threads=1,paths_powers=POWERS,thresholds=THRESHOLDS,reference='isolated fit frozen Stage 7 price archive',timing='offline sum of measured routines incl diagnostic setup; blend double counts shared setup; no reference generation cost; online median of 3 BRACE / 2 direct repeats; no accuracy extrapolation'),indent=2))
if __name__=='__main__':main()
