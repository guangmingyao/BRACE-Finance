"""Independent, tighter maturity audit and fair local-quadrature competitor.
All existing F4 prices remain frozen; no basis fitting here.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import numpy as np
from models import Model
from run_stage6 import TALL,evaluate,write_csv,rms
from run_stage7 import timed
from max8 import maximum_local_quadrature

def main():
    P=Model('F4',8);out=Path('stage8_results/max_audit');out.mkdir(exist_ok=True);rows=[];aud=[]
    for seed in (42,142,242):
        with np.load(Path('stage8_results/f4')/f'F4_d8_{seed}.npz') as f:x=f['x'];oldY=f['Y'];preds={k:f[k] for k in ('baseline18','graded18','short24')}
        for nz,ny in [(8,32),(16,64)]:
            pred,sec=timed(lambda:np.column_stack([maximum_local_quadrature(P,x,t,nz,ny) for t in TALL]))
            preds[f'local_GH_GL_{nz}x{ny}']=pred
            rows.append(dict(case='F4',d=8,seed=seed,method=f'local_GH_GL_{nz}x{ny}',offline_seconds=0.,online_seconds=sec,total_seconds=sec))
        coarse=np.column_stack([maximum_local_quadrature(P,x,t,32,96) for t in TALL])
        fine=np.column_stack([maximum_local_quadrature(P,x,t,64,192) for t in TALL]);u=np.abs(fine-coarse)
        for k,y in preds.items():
            row=next((r for r in rows if r['seed']==seed and r['method']==k),None)
            if row is None:row=dict(case='F4',d=8,seed=seed,method=k);rows.append(row)
            row.update(evaluate(fine,u,y))
        near=np.flatnonzero((TALL>0)&(TALL<=.01))
        aud.append(dict(seed=seed,near_reference_change=rms(fine[:,near]-oldY[:,near])/rms(fine[:,near]),
                        near_reference_uncertainty=rms(u[:,near])/rms(fine[:,near])))
        np.savez_compressed(out/f'F4_d8_{seed}.npz',x=x,t=TALL,Y=fine,U=u,**preds)
        write_csv(out/'records.csv',rows);write_csv(out/'reference_audit.csv',aud)
        print(seed,aud[-1],flush=True)
if __name__=='__main__':main()
