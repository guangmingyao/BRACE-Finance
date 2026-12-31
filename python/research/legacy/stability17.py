"""Diagnostic only: incoming-to-outgoing homogeneous map of the exact
truncated-SVD slab update. No stabilization, fitting, or price selection."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import numpy as np
from scipy import linalg as la
from models import Model
from verify_results11 import raw
from recover12 import Recovery12
from run_stage17 import graded_mesh
from run_stage6 import write_csv
def transfer(sol,dt):
    X,U,_=sol.cache[round(dt,15)]
    rhs=(np.sqrt(sol.wt[:,None,None])*(-sol.B)[None,:,:]).reshape(len(sol.q)*sol.B.shape[0],sol.r)
    cont=(X@(U.T@rhs)).reshape(sol.p,sol.r,sol.r)
    return np.eye(sol.r)+np.einsum('k,kij->ij',sol.end,cont)
def main():
    out=Path('stage17_results/records');rows=[]
    for f in sorted(out.glob('*_fit.npz')):
        group,case,ds,ss=f.name.removesuffix('_fit.npz').split('_');d=int(ds[1:]);seed=int(ss)
        if case not in ('F4','F5'):continue
        P=Model(case,d);old=Path('stage15_results')/group/f'{case}_{ds}_{ss}_fit.npz'
        with np.load(old) as orig,np.load(f) as data:
            ix=data['assets'];C=data['baseline_C'];x=orig['fixed_x'];V,L=raw(P,x,ix)
            A,B=V@C,L@C
            # Formal infinitesimal value-fit generator, not a numerical
            # replacement for space-time recovery.
            G=-la.lstsq(A,B,cond=1e-11)[0]
            eig=np.max(la.eigvals(G).real);cond=np.linalg.cond(A)
            for J in (15,30,60,120):
                sol=Recovery12(A,B,np.ones(len(x)),graded_mesh(J),6)
                pro=np.eye(sol.r);peak=1.;rep={}
                for dt in np.diff(sol.mesh):
                    key=round(dt,15)
                    if key not in rep:rep[key]=transfer(sol,dt)
                    pro=rep[key]@pro;peak=max(peak,la.svdvals(pro)[0])
                rows.append(dict(group=group,case=case,d=d,seed=seed,slabs=J,rank=sol.r,instantaneous_abscissa=eig,value_condition=cond,terminal_map_norm=la.svdvals(pro)[0],peak_map_norm=peak))
                print(case,d,seed,J,eig,peak,flush=True)
    write_csv(Path('stage17_results/stability.csv'),rows)
if __name__=='__main__':main()
