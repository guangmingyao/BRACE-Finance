"""One-factor F3 robustness study: one parameter changed at a time.

Use the frozen full BRACE bank and sequential residual recovery. This
separate driver extends the factor decomposition to the specified rho,
without modifying the archived numerical implementation. No prices are
used in constructing the basis or solving the residual problem.
"""
import argparse, csv, json, os, sys, time
from pathlib import Path
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'research'/'legacy'))
_cwd=Path.cwd();os.chdir(ROOT/'research'/'legacy')
from models import Model, states
import grouped7
from run_stage18 import training, source, quad_resid
from run_stage11 import aset
from run_stage13 import grids, make_lift, project_metrics, ref_grid
from run_stage15 import basis15, raw_labels, FULL, free_trajectory
from run_stage17 import graded_mesh
from verify_results11 import raw
from recover12 import Recovery12
from audit_trajectory10 import eval_trajectory
from run_stage6 import TALL
from bounds9 import metrics
os.chdir(_cwd)

# Frozen before testing; baseline remains the original F3 contract.
CONFIGS={
    'baseline': (1.,1.,.35),
    'strike_low':(.8,1.,.35), 'strike_high':(1.2,1.,.35),
    'vol_low':(1.,.75,.35), 'vol_high':(1.,1.25,.35),
    'corr_low':(1.,1.,.10), 'corr_high':(1.,1.,.70),
}
SEEDS=(31021,31031,31041)
_ORIGINAL_FACTOR=grouped7.factor_parts
def variant_factor(P):
    if not hasattr(P,'robustness_rho'):
        return _ORIGINAL_FACTOR(P)
    a=np.sqrt(P.robustness_rho)*P.vol
    v=np.diag(P.C)-a*a
    if np.min(v)<=0 or not np.allclose(P.C,np.diag(v)+np.outer(a,a),rtol=1e-13,atol=1e-15):
        raise ValueError('Incorrect factor decomposition')
    return a,v

def make_variant(name):
    K,scale,rho=CONFIGS[name]
    P=Model('F3',8)
    P.strike=K
    if scale!=1:
        P.vol=P.vol*scale
        P.b=P.r-P.div-.5*P.vol**2
    if rho!=.35:
        P.rho=(1-rho)*np.eye(P.d)+rho*np.ones((P.d,P.d))
    if scale!=1 or rho!=.35:
        P.C=P.rho*P.vol[:,None]*P.vol[None,:]
    P.robustness_rho=rho
    return P

def run(name,seed,out):
    P=make_variant(name)
    grouped7.factor_parts=variant_factor
    try:
        return _run(P,name,seed,out)
    finally:
        grouped7.factor_parts=_ORIGINAL_FACTOR

def _run(P,name,seed,out):
    t0=time.perf_counter()
    out.mkdir(parents=True,exist_ok=True)
    stem=f'{name}_{seed}'
    if any(out.glob(stem+'_*')):
        raise FileExistsError('Refusing to overwrite existing results: '+stem)
    ix=aset(P);X=training(P,seed);V,L=raw(P,X,ix)
    Xs=states(P.d,128,seed+1330000);Vs,Ls=raw(P,Xs,ix)
    C,counts=basis15(P,X,V,L,Xs,Vs,Ls,len(ix),raw_labels(P,Xs),FULL)
    v,l=V@C,L@C
    mesh=graded_mesh(60)
    sol=Recovery12(v,l,np.ones(len(X)),mesh,6)
    tt=(mesh[:-1,None]+np.diff(mesh)[:,None]*sol.q).ravel()
    F=source(P,X,seed)(tt)
    force=np.array([sol.Q.T@(sol.sw[:,None]*a) for a in F.reshape(len(X),60,len(sol.q)).transpose(1,0,2)])
    tr,co=free_trajectory(sol,force)
    cont=np.max(abs(tr[1:]-(tr[:-1]+co[:-1]@sol.end)),initial=0.)
    assert cont<1e-9 and np.max(abs(tr[0]))==0.
    obj=quad_resid(v,l,mesh,sol.q,sol.wt,tr,co,F)
    np.savez_compressed(out/(stem+'_fit.npz'),C=C,assets=ix,mesh=mesh,trace=tr,coefficients=co,training=X,
                        vol=P.vol,div=P.div,Cov=P.C,drift=P.b,strike=P.strike,rho=P.robustness_rho)
    z,dz=eval_trajectory(mesh,tr,co,TALL)
    xx=grids(P,seed);ev={};preds={}
    for law,x in xx.items():
        vv,ll=raw(P,x,ix);ell,R=make_lift(P,x).fields(TALL)
        vv,ll=vv@C,ll@C
        y=ell+vv@z
        np.testing.assert_allclose(y[:,0],P.payoff(x),atol=1e-12,rtol=1e-12)
        ev[law]=(vv,ell,vv@dz+ll@z+R,y)
        preds[law+'__march60']=y
    # All predictions fixed and stored before reference integration.
    np.savez_compressed(out/(stem+'_pred.npz'),t=TALL,**{'x_'+law:x for law,x in xx.items()},**preds)
    print(stem,'fit frozen',round(time.perf_counter()-t0,2),flush=True)
    ref={law:ref_grid(P,x,seed+1880000,15,8) for law,x in xx.items()}
    np.savez_compressed(out/(stem+'_reference.npz'),t=TALL,**{f'{law}_{tag}':ys[i] for law,ys in ref.items() for i,tag in enumerate(('Y','U'))})
    K,scale,rho=CONFIGS[name]
    row=dict(case='F3',d=P.d,config=name,seed=seed,strike=K,vol_scale=scale,correlation=rho,rank=C.shape[1],
             sampled_residual=obj,continuity=cont,**counts)
    for law,(vv,ell,R,y) in ev.items():
        q=project_metrics(*ref[law],y,ell,vv,R)
        q.update(metrics(P,xx[law],TALL,y))
        row.update({k if law=='fixed' else 'narrow_'+k:v for k,v in q.items()})
    with (out/(stem+'_records.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerow(row)
    print(stem,'DONE',row['relative_rms'],row['reference_uncertainty'],round(time.perf_counter()-t0,2),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('config',choices=CONFIGS)
    p.add_argument('--seed',type=int,choices=SEEDS,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    run(a.config,a.seed,a.out.resolve())
if __name__=='__main__':main()
