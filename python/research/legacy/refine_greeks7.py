"""Revalidate frozen F3/F5 Delta/Gamma predictions with collective independent
conditional Greeks and a finer RQMC budget; preserve original references."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,json
from pathlib import Path
import numpy as np
from models import Model
from collective7 import conditional_collective
from run_stage6 import write_csv

def main():
 p=argparse.ArgumentParser();p.add_argument('--input',nargs='+',type=Path,default=[Path('stage7_results/f5_8'),Path('stage7_results/regression')])
 p.add_argument('--output',type=Path,default=Path('stage7_results/refined_greeks'));p.add_argument('--power',type=int,default=15);p.add_argument('--reps',type=int,default=8)
 a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);(a.output/'settings.json').write_text(json.dumps(vars(a),default=str,indent=2))
 rows=[];audit=[]
 for folder in a.input:
  for path in sorted(folder.glob('greeks_F[35]_d*_*.npz')):
   _,case,ds,corr,seed=path.stem.split('_');P=Model(case,int(ds[1:]),corr);seed=int(seed)
   with np.load(path) as f:
    x=f['x'];t=f['t'];pred={k:f[k] for k in f.files if k not in ('x','t') and not k.startswith(('Y_','U_'))}
   refs={};unc={}
   for i in ([0,P.d-1] if case=='F5' else [0]):
    vals=[conditional_collective(P,x,tm,2**a.power,a.reps,seed=976001,asset=i) for tm in t]
    refs[i],unc[i]=(np.stack(q,axis=1) for q in zip(*vals))
    with np.load(path) as f:old=f[f'Y_a{i}'];oldU=f[f'U_a{i}']
    for j,tm in enumerate(t):
     den=np.sqrt(np.mean(refs[i][:,j]**2,axis=0));den0=np.sqrt(np.mean(old[:,j]**2,axis=0))
     change=np.sqrt(np.mean((refs[i][:,j]-old[:,j])**2,axis=0))/np.maximum(den,1e-300)
     ua=np.sqrt(np.mean(oldU[:,j]**2,axis=0))/np.maximum(den0,1e-300)
     ub=np.sqrt(np.mean(unc[i][:,j]**2,axis=0))/np.maximum(den,1e-300)
     audit.append(dict(case=case,d=P.d,seed=seed,asset=i,tau=tm,old_delta_uncertainty=ua[0],old_gamma_uncertainty=ua[1],new_delta_uncertainty=ub[0],new_gamma_uncertainty=ub[1],delta_reference_change=change[0],gamma_reference_change=change[1]))
   for name,yh in pred.items():
    method,ds=name.rsplit('_a',1);i=int(ds);y=refs[i];u=unc[i]
    for j,tm in enumerate(t):
     den=np.sqrt(np.mean(y[:,j]**2,axis=0));e=np.sqrt(np.mean((yh[:,j]-y[:,j])**2,axis=0));un=np.sqrt(np.mean(u[:,j]**2,axis=0))/np.maximum(den,1e-300)
     rows.append(dict(case=case,d=P.d,correlation=corr,seed=seed,method=method,asset=i,tau=tm,delta_relative_rms=e[0]/max(den[0],1e-300),gamma_relative_rms=e[1]/max(den[1],1e-300),delta_reference_uncertainty=un[0],gamma_reference_uncertainty=un[1],delta_absolute_rms=e[0],gamma_absolute_rms=e[1]))
   np.savez_compressed(a.output/path.name,x=x,t=t,**{f'Y_a{k}':v for k,v in refs.items()},**{f'U_a{k}':v for k,v in unc.items()},**pred)
   write_csv(a.output/'greeks.csv',rows);write_csv(a.output/'reference_audit.csv',audit);print(path.name,'refined',flush=True)
if __name__=='__main__':main()
