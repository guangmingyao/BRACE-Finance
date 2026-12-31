"""A fresh 512-state independently scrambled F4 validation, disjoint from
all archived price grids, training, guards and residual screening.
The fitted coefficients remain frozen; independent 32x96 vs 24x96 direct
factor quadrature difference is a convergence diagnostic, not a proof."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import numpy as np
from models import Model,states
from run_stage6 import TALL,evaluate,timed,write_csv
from audit_trajectory10 import eval_trajectory
from verify_results11 import raw
from proxy12 import PartialMaxLift
from max8 import maximum_local_quadrature
from bounds9 import metrics
def main():
    P=Model('F4',8);root=Path('stage12_results/f4');out=Path('stage12_results/fresh');out.mkdir(exist_ok=True);rows=[]
    for path in sorted(root.glob('F4_d8_*.npz')):
        seed=int(path.stem.split('_')[-1]);x=states(8,512,seed+1120000);f=np.load(path);b=np.load(Path('stage12_results/budget')/path.name)
        C=f['C'];mesh=f['mesh'];(V,L),bs=timed(raw,P,x,list(range(8)));phi=V@C;pred={};elapsed={}
        for tag in ('t00','t50','t75'):
            theta=int(tag[1:])/100;e,es=timed(PartialMaxLift(P,x,theta,4,40).values,TALL)
            for mode in ('proxy','free','lower','budget'):
                m=tag+'_'+mode;src=b if mode=='budget' else f
                z,_=eval_trajectory(mesh,src[m+'_trace'],src[m+'_coefficients'],TALL)
                pred[m],ts=timed(lambda:e+phi@z)
                elapsed[m]=es+(bs+ts if mode!='proxy' else 0.)
        for nz,ny in [(4,24),(6,32),(8,40),(12,48)]:
            m=f'direct_{nz}_{ny}';pred[m],elapsed[m]=timed(lambda:np.column_stack([maximum_local_quadrature(P,x,t,nz,ny) for t in TALL]))
        # Independent references after frozen predictions.
        Y,yt=timed(lambda:np.column_stack([maximum_local_quadrature(P,x,t,32,96) for t in TALL]))
        Y0,yt0=timed(lambda:np.column_stack([maximum_local_quadrature(P,x,t,24,96) for t in TALL]))
        U=abs(Y-Y0)
        for m,p in pred.items():
            rows.append(dict(seed=seed,method=m,points=512,online_seconds=elapsed[m],reference_seconds=yt+yt0,**evaluate(Y,U,p),**metrics(P,x,TALL,p)))
            print(seed,m,rows[-1]['relative_rms'],flush=True)
        np.savez_compressed(out/path.name,x=x,t=TALL,Y=Y,U=U,Y24=Y0,**pred);write_csv(out/'records.csv',rows);f.close();b.close()
if __name__=='__main__':main()
