"""Measure frozen-fit projection/recovery errors against reused RQMC references."""
import os,sys,argparse,csv
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('repository',type=Path);p.add_argument('--power',type=int,default=13);p.add_argument('--records',type=Path,default=Path(__file__).resolve().parent)
a=p.parse_args(); root=a.repository.resolve()/'research'/'legacy';out=a.records.resolve()
sys.path.insert(0,str(root));os.chdir(root)
from models import Model
from run_stage13 import project_metrics,make_lift
from verify_results11 import raw
from audit_trajectory10 import eval_trajectory
from run_stage17 import graded_mesh
P=Model('F3',500);rows=[]
for seed in (31021,31031,31041):
    stem=f'F3_d500_{seed}'
    ref=out/(stem+f'_reused_reference_p{a.power}.npz')
    if not ref.exists():continue
    with np.load(ref) as rr,np.load(out/(stem+'_fit.npz')) as fit,np.load(out/(stem+'_pred.npz')) as pred:
        for law in ('fixed','narrow'):
            x=pred['x_'+law];C=fit['C'];V,L=raw(P,x,fit['assets'].tolist());V=V@C;L=L@C
            ell,R=make_lift(P,x).fields(pred['t']);Y,U=rr[law+'_Y'],rr[law+'_U']
            for method in ('march60','global60'):
                tr=fit[method+'_trace'];co=fit[method+'_coefficients']
                assert C.shape[1]==45 and np.all(np.isfinite(C))
                assert np.max(abs(tr[0]))==0.
                np.testing.assert_allclose(tr[1:],tr[:-1]+co[:-1]@np.array([2.,0.,2.,0.,2.,0.]),atol=1e-10,rtol=1e-10)
                z,dz=eval_trajectory(graded_mesh(60),tr,co,pred['t'])
                y=ell+V@z;res=V@dz+L@z+R
                np.testing.assert_allclose(y,pred[law+'__'+method],atol=1e-10,rtol=1e-9)
                np.testing.assert_allclose(y[:,0],P.payoff(x),atol=1e-12,rtol=1e-12)
                m=project_metrics(Y,U,y,ell,V,res)
                assert m['pythagorean_defect']<1e-12
                rows.append(dict(seed=seed,method=method,law=law,reference_power=a.power,rank=C.shape[1],**m))
                print(seed,method,law,*[f'{m[k]:.4e}' for k in ('relative_rms','projection_rms','recovery_gap','reference_uncertainty')],flush=True)
if rows:
    with open(out/f'reused_metrics_p{a.power}.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
