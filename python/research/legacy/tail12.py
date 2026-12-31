"""Freeze the largest observed F4 residual state, then compare independent
direct quadrature prices with original and remedial trajectories.
This is a post-diagnostic case study, never a training point."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import numpy as np
from models import Model
from verify_results11 import raw
from proxy12 import PartialMaxLift
from audit_trajectory10 import eval_trajectory
from max8 import maximum_local_quadrature
from run_stage6 import write_csv
def main():
    P=Model('F4',8);root=Path('stage12_results');out=root/'summary';rows=[];points=[]
    for seed in (42,142,242):
        for rep in (0,1):
            with np.load(root/'estimator_refined'/f'new_f4_F4_d8_{seed}_r{rep}.npz') as f:
                R=f['t75_free'];i,j=np.unravel_index(np.argmax(abs(R)),R.shape);x=f['x'][i:i+1];t=np.array([.0001,.0005,.001,float(f['qt'][j]),.01,.05,.25,.5,1.]);t=np.unique(t)
                points.append(dict(seed=seed,rep=rep,index=int(i),peak_time=float(f['qt'][j]),peak_residual=float(R[i,j]),**{f'x{k}':v for k,v in enumerate(x[0])}))
            V,L=raw(P,x,list(range(8)));lp=PartialMaxLift(P,x,.75,4,40);ell,r=lp.fields(t);pred={};res={}
            for folder,methods in [('f4',['t75_free','t75_lower']),('budget',['t75_budget']),('stabilized',['t75_stable_free','t75_stable_lower'])]:
                p=root/folder/f'F4_d8_{seed}.npz'
                if not p.exists():continue
                with np.load(p) as f:
                    C=f['C'];mesh=f['mesh']
                    for m in methods:
                        z,dz=eval_trajectory(mesh,f[m+'_trace'],f[m+'_coefficients'],t);pred[m]=(ell+V@C@z)[0];res[m]=(r+V@C@dz+L@C@z)[0]
            Y=np.array([maximum_local_quadrature(P,x,s,32,96)[0] for s in t]);Y0=np.array([maximum_local_quadrature(P,x,s,24,96)[0] for s in t])
            for m,y in pred.items():
                rows.extend(dict(seed=seed,rep=rep,method=m,tau=s,pred=v,reference=yref,reference_difference=abs(yref-ylo),residual=rv,abs_error=abs(v-yref)) for s,v,yref,ylo,rv in zip(t,y,Y,Y0,res[m]))
    write_csv(out/'tail_locations.csv',points);write_csv(out/'tail_case_study.csv',rows)
    print('tail audit',len(rows),'rows')
if __name__=='__main__':main()
