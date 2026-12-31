"""Standalone matched direct pricing costs on Stage 8 low-dimensional grids.
No references in direct pricing. The reference arrays are read afterwards.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse
from pathlib import Path
import numpy as np
from models import Model,states
from run_stage6 import TALL,evaluate,write_csv
from run_stage7 import timed
from references import maximum_quadrature,geometric_call
from collective7 import conditional_collective

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=Path('stage8_results/direct'));a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True);rows=[]
    for group,case,d,seeds,n in [('regression','F1',1,[42],64),('regression','F2',8,[42],64),('regression','F3',8,[42],64),('f4','F4',8,[42,142,242],256),('lift','F5',8,[42,142,242],256)]:
        P=Model(case,d)
        for seed in seeds:
            x=states(d,n,seed+100000);methods=[]
            def run(label,f,**kw):
                y,sec=timed(lambda:np.column_stack([f(t) for t in TALL]))
                methods.append((dict(case=case,d=d,seed=seed,method=label,offline_seconds=0.,online_seconds=sec,total_seconds=sec,
                        validation=n,**kw),y))
            if case in ('F1','F2'):run('analytic',lambda t:geometric_call(P,x,t))
            elif case=='F4':
                for k,l in [(8,32),(16,64)]:run(f'GH_GL_{k}x{l}',lambda t:maximum_quadrature(P,x,t,k,l),factor_order=k,threshold_order=l)
            else:
                for k in (4096,16384):run(f'collective_{k}x2',lambda t:conditional_collective(P,x,t,k,2,seed+800000)[0],paths=k,reps=2)
            with np.load(Path('stage8_results')/group/f'{case}_d{d}_{seed}.npz') as f:
                assert np.array_equal(f['x'],x) and np.array_equal(f['t'],TALL)
                Y,U=f['Y'],f['U']
            for row,y in methods:row.update(evaluate(Y,U,y));rows.append(row)
            np.savez_compressed(a.output/f'{case}_d{d}_{seed}.npz',x=x,t=TALL,Y=Y,U=U,**{r['method']:y for r,y in methods})
            write_csv(a.output/'records.csv',rows)
            print(case,seed,[(r['method'],r['relative_rms'],r['total_seconds']) for r,y in methods],flush=True)
if __name__=='__main__':main()
