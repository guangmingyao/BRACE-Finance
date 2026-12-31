"""Fixed-space temporal diagnostic on the analytical F1 benchmark.

No new trial-space features, financial parameters or pricing labels are used.
The same frozen spatial span and recovery points are used for every
space-time solve. The finite fine-grid reference approximates the trajectory of the selected
recovery method with finer temporal resolution. It is not an exact price or
a convergence proof. For global recovery it approximates the fixed sampled minimizer. We report the analytical total price error separately.

Usage: python temporal_diagnostic.py /path/to/BRACE-Finance --out temporal
"""
import argparse,csv,os,sys,time,json
from pathlib import Path
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[key]='1'
import numpy as np
from scipy.special import roots_legendre
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('repository',type=Path);p.add_argument('--out',type=Path,required=True)
p.add_argument('--solver',choices=['global','sequential'],default='global')
a=p.parse_args();repo=a.repository.resolve();out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(repo/'research'/'legacy'))
os.chdir(repo/'research'/'legacy')
from models import Model
from run_stage18 import training
from run_stage13 import make_lift
from verify_results11 import raw
from global18 import Global18
from recover12 import Recovery12
from run_stage15 import free_trajectory
from audit_trajectory10 import eval_trajectory
from references import geometric_call
from threadpoolctl import threadpool_limits
P=Model('F1',1);seed=31021
arc=repo/'research'/'validation'/'stage20_results'/'records'
fit=np.load(arc/f'F1_d1_{seed}_fit.npz');pred=np.load(arc/f'F1_d1_{seed}_pred.npz')
C=fit['C'];ix=fit['assets'].tolist();x=pred['x_fixed'];X=training(P,seed)
def mesh(J):
    assert J%15==0
    edge=np.r_[0.,2.**np.arange(-14,1)]
    return np.r_[np.concatenate([np.linspace(l,h,J//15+1)[:-1] for l,h in zip(edge[:-1],edge[1:])]),1.]
# Integrated common diagnostic over independent ordinary held-out states,
# on a fixed, fine graded quadrature, excluding maturity derivative.
m=mesh(120);q,w=roots_legendre(14);q=(q+1)/2;w=w/2
tt=(m[:-1,None]+np.diff(m)[:,None]*q).ravel()
wt=(np.diff(m)[:,None]*w).ravel()
def l2(y):return float(np.sqrt(np.mean(np.sum(y*y*wt[None,:],axis=1))))
with threadpool_limits(limits=1):
    V,L=raw(P,X,ix);V=V@C;L=L@C
    ve,_=raw(P,x,ix);ve=ve@C
    lift=make_lift(P,X);el=make_lift(P,x).fields(tt)[0]
    truth=np.column_stack([geometric_call(P,x,t) for t in tt])
    den=l2(truth)
    def solve(J,degree):
        start=time.perf_counter();ms=mesh(J);solver=(Global18 if a.solver=="global" else Recovery12)(V,L,np.ones(len(X)),ms,degree)
        force=solver.prepare(lambda t:-lift.fields(t)[1]) if hasattr(solver,'prepare') else np.array([solver.Q.T@(solver.sw[:,None]*(-lift.fields(l+solver.q*(h-l))[1])) for l,h in zip(ms[:-1],ms[1:])])
        tr,co=solver.solve(force) if a.solver=="global" else free_trajectory(solver,force)
        assert np.max(abs(tr[0]))==0
        np.testing.assert_allclose(tr[1:],tr[:-1]+co[:-1]@solver.end,atol=1e-10,rtol=1e-10)
        z,_=eval_trajectory(ms,tr,co,tt)
        y=el+ve@z
        print('degree',degree,'slabs',J,'s',round(time.perf_counter()-start,2),'total_error',l2(y-truth)/den,flush=True)
        return y
    # Reference independence is assessed by changing only fixed-space
    # temporal discretization. This is not an independently exact price.
    coarse_fine=solve(240,6);fine=solve(480,6)
    fine_change=l2(coarse_fine-fine)/den
    print('fine reference change',fine_change,flush=True)
    rows=[]
    for degree in (1,3,6):
        previous=None
        for J in (15,30,60,120):
            y=solve(J,degree);e=l2(y-fine)/den
            rows.append(dict(case='F1',seed=seed,solver=a.solver,rank=C.shape[1],degree=degree,slabs=J,temporal_difference=e,total_price_error=l2(y-truth)/den,fine_reference_change=fine_change,observed_slope='' if previous is None else np.log2(previous/e)))
            previous=e
    with (out/'temporal_diagnostic.csv').open('w') as f:
        wcsv=csv.DictWriter(f,fieldnames=list(rows[0]));wcsv.writeheader();wcsv.writerows(rows)
    np.savez_compressed(out/'temporal_fine_reference.npz',times=tt,weights=wt,ordinary_states=x,price_fine=fine,price_coarse_fine=coarse_fine,analytical=truth)
print('PASS: all trajectories satisfy continuity and initial correction trace',flush=True)
