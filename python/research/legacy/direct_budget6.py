"""Supplementary higher-budget F5 direct methods on the exact primary grid.
Uses fresh independent competitor scrambles; reference values loaded only
after all new predictions for a seed are fixed."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,time
from pathlib import Path
import numpy as np
from models import Model
from references import rqmc
from reference_refinement import conditional_rqmc
from run_stage6 import evaluate,write_csv,TALL

def main():
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,default=Path('stage6_results/main'))
    p.add_argument('--output',type=Path,default=Path('stage6_results/direct_budget'))
    p.add_argument('--powers',nargs='+',type=int,default=[14,15]);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    rows=[]
    for path in sorted(a.input.glob('F5_d*_*.npz')):
        case,ds,seed=path.stem.split('_');d=int(ds[1:]);seed=int(seed);P=Model(case,d)
        with np.load(path) as f:x=f['x'];t=f['t']
        np.testing.assert_array_equal(t,TALL)
        results=[]
        for power in a.powers:
            for name,make,offset in [('RQMC',rqmc,800000),('conditional_RQMC',conditional_rqmc,900000)]:
                st=time.perf_counter()
                pred=np.column_stack([make(P,x,tm,2**power,2,seed+offset)[0] for tm in t])
                sec=time.perf_counter()-st
                results.append((name+'_'+str(2**power)+'x2',power,pred,sec))
        with np.load(path) as f:Y=f['Y'];U=f['U']
        preds={}
        for name,power,pred,sec in results:
            rows.append(dict(case=case,d=d,seed=seed,method=name,mesh='direct',validation=len(x),
                 paths=2**power,replicates=2,offline_seconds=0.,online_seconds=sec,total_seconds=sec,
                 **evaluate(Y,U,pred),status='ok'))
            preds[name]=pred;print(case,seed,name,rows[-1]['relative_rms'],sec,flush=True)
        np.savez_compressed(a.output/path.name,x=x,t=t,Y=Y,U=U,**preds)
        write_csv(a.output/'records.csv',rows)
if __name__=='__main__':main()
