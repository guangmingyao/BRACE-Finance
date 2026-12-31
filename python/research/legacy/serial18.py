"""Serial (one BLAS thread) standalone cost for 6 fresh F5 100D seeds.
Same 64 ordinary states and nine maturities; no reference cost in timer.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import time
from pathlib import Path
import numpy as np
from models import Model,states,sobol_normal
from run_stage18 import training,source,PROTOCOL
from run_stage17 import graded_mesh
from run_stage15 import basis15,FULL,raw_labels,free_trajectory
from run_stage13 import grids,lift_values
from run_stage11 import aset
from verify_results11 import raw
from sampling5 import sample
from recover12 import Recovery12
from global18 import Global18
from audit_trajectory10 import eval_trajectory
from collective7 import conditional_collective
from run_stage6 import TALL,timed,write_csv,evaluate

def fit(P,seed,x,method):
    st=time.perf_counter();ix=aset(P);X=training(P,seed);V,L=raw(P,X,ix)
    xs=states(P.d,128,seed+1330000);Vs,Ls=raw(P,xs,ix);C,_=basis15(P,X,V,L,xs,Vs,Ls,len(ix),raw_labels(P,xs),FULL)
    if method=='transport60':
        xt=sample(P,256,seed+1335000,'transport')[0];vt,lt=raw(P,xt,ix)
        X=np.vstack((X[:768],xt));V=np.vstack((V[:768],vt));L=np.vstack((L[:768],lt))
    mesh=graded_mesh(60);sol=(Global18 if method=='global60' else Recovery12)(V@C,L@C,np.ones(len(X)),mesh,6)
    fn=source(P,X,seed);tt=(mesh[:-1,None]+np.diff(mesh)[:,None]*sol.q).ravel();F=fn(tt)
    force=np.array([sol.Q.T@(sol.sw[:,None]*f) for f in F.reshape(len(X),60,len(sol.q)).transpose(1,0,2)])
    tr,co=sol.solve(force) if method=='global60' else free_trajectory(sol,force)
    off=time.perf_counter()-st
    st=time.perf_counter();v,_=raw(P,x,ix);ell=lift_values(P,x,TALL);z,_=eval_trajectory(mesh,tr,co,TALL);y=ell+(v@C)@z;on=time.perf_counter()-st
    return y,off,on

def main():
    out=Path('stage18_results/serial');out.mkdir(exist_ok=True)
    P=Model('F5',100);sobol_normal(8,32,1899999);np.ones((16,16))@np.ones((16,16))
    for seed in PROTOCOL['seeds']['F5:100']:
        stem=f'F5_d100_{seed}';x=grids(P,seed)['fixed'];pred={};cost={}
        for m in ('march60','transport60','global60'):
            y,off,on=fit(P,seed,x,m);pred[m]=y;cost[m]=(off,on)
        for power in (10,12,14):
            y,on=timed(lambda:np.column_stack([conditional_collective(P,x,t,2**power,4,seed+1890000)[0] for t in TALL]))
            m=f'conditional_rqmc{power}';pred[m]=y;cost[m]=(0.,on)
        np.savez_compressed(out/(stem+'_pred.npz'),x=x,t=TALL,**pred)
        with np.load(Path('stage18_results/records')/(stem+'_reference.npz')) as ref,np.load(Path('stage18_results/records')/(stem+'_pred.npz')) as previous:
            rows=[]
            for m,y in pred.items():
                if 'rqmc' not in m:np.testing.assert_allclose(y,previous['fixed__'+m],atol=2e-10,rtol=2e-9)
                off,on=cost[m];rows.append(dict(case='F5',d=100,seed=seed,method=m,offline_seconds=off,online_seconds=on,total_seconds=off+on,**evaluate(ref['fixed_Y'],ref['fixed_U'],y)))
        write_csv(out/(stem+'.csv'),rows);print(stem,[(a['method'],round(a['total_seconds'],3),round(a['relative_rms'],7)) for a in rows],flush=True)
if __name__=='__main__':main()
