"""Finer-reference sensitivity for 100D F5, same frozen primary validation
grid. Re-evaluates already frozen predictions, no model fitting."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,time
from pathlib import Path
import numpy as np
from models import Model,TIMES
from collective7 import conditional_collective
from run_stage6 import write_csv,rms

def main():
 p=argparse.ArgumentParser();p.add_argument('--power',type=int,default=16);p.add_argument('--output',type=Path,default=Path('stage7_results/audit100'));a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
 rows=[];audit=[]
 for seed in (42,142):
  name=f'F5_d100_equicorrelation_{seed}.npz'
  with np.load(Path('stage7_results/refined_scale')/name) as f:
   x=f['x'];t=f['t'];j=np.searchsorted(t,TIMES[1:]);old=f['Y'][:,j];U0=f['U'][:,j]
   preds={m:f[m][:,j] for m in f.files if m not in ('x','t','Y','U')}
  with np.load(Path('stage7_results/sampling')/name) as f:
   np.testing.assert_array_equal(x,f['x']);preds.update({m:f[m][:,j] for m in f.files if m not in ('x','t','Y','U')})
  st=time.perf_counter()
  Y,U=(np.column_stack(v) for v in zip(*(conditional_collective(Model('F5',100),x,tm,2**a.power,8,seed=978001) for tm in TIMES[1:])))
  den=rms(Y)
  audit.append(dict(seed=seed,power=a.power,reps=8,old_uncertainty=rms(U0)/rms(old),new_uncertainty=rms(U)/den,relative_change=rms(Y-old)/den,reference_seconds=time.perf_counter()-st))
  for m,v in preds.items():rows.append(dict(seed=seed,method=m,original_error=rms(v-old)/rms(old),fine_error=rms(v-Y)/den,fine_uncertainty=rms(U)/den))
  write_csv(a.output/'reference_audit.csv',audit);write_csv(a.output/'records.csv',rows);np.savez_compressed(a.output/name,x=x,t=TIMES[1:],Y=Y,U=U,**preds)
  print(seed,audit[-1],flush=True)
if __name__=='__main__':main()
