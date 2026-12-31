"""Fixed 1024-state per-bank microbenchmark for scalability (not PDE timing)."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,math,time
from pathlib import Path
import numpy as np
from models import Model,states
from grouped7 import grouped_bank,grouping,tensor
from run_stage5 import bank
from cumulant6 import cumulant_bank
from run_stage6 import write_csv

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=Path('stage7_results/grouped_benchmark.csv'));a=p.parse_args();rows=[]
 for d in (8,16,32,50,100):
  P=Model('F5',d);tensor.cache_clear();cold=None;times=[];errv=np.nan;errl=np.nan;dense=[]
  for seed in (42,142,242):
   x=states(d,1024,seed);st=time.perf_counter();v,l,_=grouped_bank(P,x);sec=time.perf_counter()-st
   if cold is None:cold=sec
   else:times.append(sec)
   if d<=16:
    st=time.perf_counter();A,B,_=bank(P,x);C,D,_=cumulant_bank(P,x);dense.append(time.perf_counter()-st)
    errv=np.nanmax([errv,np.max(abs(v-np.column_stack((A,C))))]);errl=np.nanmax([errl,np.max(abs(l-np.column_stack((B,D))))])
  G=len(grouping(P)[2])
  row=dict(d=d,states=1024,groups=G,raw_columns=v.shape[1],dense_multisets_order5=math.comb(d+4,5),max_group_tensor_entries=G**5,
       grouped_cold_seconds=cold,grouped_warm_median_seconds=np.median(times),dense_median_seconds=np.median(dense) if dense else np.nan,
       max_value_discrepancy=errv,max_operator_discrepancy=errl,raw_pair_bytes=v.nbytes+l.nbytes)
  rows.append(row);write_csv(a.output,rows);print(row,flush=True)
if __name__=='__main__':main()
