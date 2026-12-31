"""Serial matched-workload comparison. No fitting uses reference values.
Every method evaluates all ordinary states and all augmented maturities.
Direct MC and PCA RQMC share the same model-known fixed spread control.
Wall times measured in a single process, one BLAS thread, after warm-up.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from pathlib import Path
from models import Model,states,sobol_normal
from run_stage13 import grids,interface,lift_values
from run_stage11 import aset
from run_stage14 import source_full
from run_stage15 import basis15,FULL,raw_labels,free_trajectory
from verify_results11 import raw
from stress9 import stress_states
from sampling5 import sample
from recover12 import Recovery12
from recovery8 import mesh8
from audit_trajectory10 import eval_trajectory
from collective7 import conditional_collective
from max8 import maximum_local_quadrature
from run_stage6 import TALL,timed,evaluate,write_csv
import time

def fixed(P,seed):
    return np.vstack([states(P.d,1024,seed+1300000)[:512],interface(P,128,seed+1310000),stress_states(P,128,seed+1320000),interface(P,128,seed+1311000),stress_states(P,128,seed+1321000)])
def fit(P,seed,x,mode):
    ix=aset(P);st=time.perf_counter()
    X=fixed(P,seed);V,L=raw(P,X,ix)
    xs=states(P.d,128,seed+1330000);Vs,Ls=raw(P,xs,ix)
    C,_=basis15(P,X,V,L,xs,Vs,Ls,len(ix),raw_labels(P,xs),FULL)
    if mode=='transport':
        Xt=sample(P,256,seed+1335000,'transport')[0];vt,lt=raw(P,Xt,ix)
        X=np.vstack([X[:768],Xt]);V=np.vstack([V[:768],vt]);L=np.vstack([L[:768],lt])
    mesh=mesh8('dyadic');sol=Recovery12(V@C,L@C,np.ones(len(X)),mesh,6)
    full,_,_=source_full(P,X,seed,sol)
    force=np.array([sol.Q.T@(sol.sw[:,None]*f) for f in full]);tr,co=free_trajectory(sol,force)
    offline=time.perf_counter()-st
    st=time.perf_counter();v,_=raw(P,x,ix);ell=lift_values(P,x,TALL);z,_=eval_trajectory(mesh,tr,co,TALL)
    y=ell+(v@C)@z;online=time.perf_counter()-st
    return y,offline,online
def direct(P,x,power,seed,method):
    n=2**power;F=P.gaussian_factor();s=np.exp(x);v=[]
    for t in TALL:
        if t==0:v.append(P.payoff(x));continue
        h=[];disc=np.exp(-P.r*t);cv=s@(P.signed_w*np.exp(-P.div*t)) if P.case=='F5' else None
        for rep in range(4):
            Z=(sobol_normal(P.d,n,seed+rep) if method=='pca_rqmc' else np.random.default_rng(seed+rep).standard_normal((n,P.d)))
            A=np.exp(t*P.b+np.sqrt(t)*(Z@F.T))
            if P.case=='F5':
                lin=s@(A*P.signed_w).T;y=disc*np.maximum(lin-P.strike,0)-.5*(disc*lin-cv[:,None])
            else:
                y=np.maximum(np.max(s[:,None,:]*A[None,:,:],axis=-1)-P.strike,0)*disc
            h.append(y.mean(axis=1))
        v.append(np.mean(h,axis=0))
    return np.column_stack(v)
def compare(P,seed,group):
    stem=f'{P.case}_d{P.d}_{seed}';x=grids(P,seed)['fixed'];old=Path('stage15_results')/group/stem
    fitpath=old.with_name(stem+'_fit.npz')
    with np.load(fitpath) as f:np.testing.assert_allclose(fixed(P,seed),f['fixed_x'],atol=0,rtol=0)
    predictions={};times={}
    for mode in ('fixed','transport'):
        y,off,on=fit(P,seed,x,mode);predictions[mode]=y;times[mode]=(off,on)
        print(stem,mode,round(off,3),round(on,3),flush=True)
    for pow in (10,12,14):
        for method in ('mc','pca_rqmc','conditional_rqmc') if P.case=='F5' else ('mc','pca_rqmc'):
            if method=='conditional_rqmc':fn=lambda:np.column_stack([conditional_collective(P,x,t,2**pow,4,seed+1781000)[0] for t in TALL])
            else:fn=lambda:direct(P,x,pow,seed+1780000,method)
            y,on=timed(fn);name=method+str(pow);predictions[name]=y;times[name]=(0.,on)
            print(stem,name,round(on,3),flush=True)
    if P.case=='F4':
        for nz,ny in [(12,48),(24,96)]:
            name=f'quadrature{nz}x{ny}';y,on=timed(lambda:np.column_stack([maximum_local_quadrature(P,x,t,nz,ny) for t in TALL]))
            predictions[name]=y;times[name]=(0.,on)
    out=Path('stage17_results/competition');out.mkdir(exist_ok=True)
    np.savez_compressed(out/(stem+'_pred.npz'),x=x,t=TALL,**predictions)
    r=old.with_name(stem+'_reference.npz')
    if not r.exists():r=Path('stage14_results/main')/r.name
    with np.load(r) as f,np.load(old.with_name(stem+'_pred.npz')) as orig:
        Y,U=f['fixed_Y'],f['fixed_U'];np.testing.assert_array_equal(x,orig['x_fixed'])
        for mode in ('fixed','transport'):
            np.testing.assert_allclose(predictions[mode],orig['fixed__fixed_'+('full' if mode=='fixed' else 'transport')],atol=2e-7,rtol=2e-6)
        rows=[]
        for name,y in predictions.items():
            off,on=times[name];q=evaluate(Y,U,y)
            rows.append(dict(case=P.case,d=P.d,seed=seed,method=name,offline_seconds=off,online_seconds=on,total_seconds=off+on,**q))
    write_csv(out/(stem+'.csv'),rows)
def main():
    # Warm-up small exact Gaussian draw and BLAS, exclude reference computations.
    np.ones((16,16))@np.ones((16,16));sobol_normal(8,32,1789999)
    for case,d,group,seeds in [('F4',8,'primary',(644,744,844)),('F5',100,'confirmation',(1245,1345,1445))]:
        for seed in seeds:compare(Model(case,d),seed,group)
if __name__=='__main__':main()
