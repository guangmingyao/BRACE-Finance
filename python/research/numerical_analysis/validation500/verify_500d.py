"""Replay price trajectories, verify trace and projection/recovery metrics."""
import argparse, csv, os, sys
from pathlib import Path
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('repository',type=Path)
p.add_argument('--records',type=Path,default=Path(__file__).resolve().parent)
a=p.parse_args()
legacy=a.repository.resolve()/'research'/'legacy'
out=a.records.resolve()
sys.path.insert(0,str(legacy))
os.chdir(legacy)
from models import Model
from run_stage13 import project_metrics, make_lift
from run_stage17 import graded_mesh
from verify_results11 import raw
from audit_trajectory10 import eval_trajectory
from run_stage6 import TALL
P=Model('F3',500); checked=0
for seed in (31021,31031,31041):
    stem=f'F3_d500_{seed}'
    fit=np.load(out/(stem+'_fit.npz')); pred=np.load(out/(stem+'_pred.npz')); ref=np.load(out/(stem+'_reference.npz'))
    with open(out/(stem+'_records.csv')) as f:
        rr=list(csv.DictReader(f))
    C=fit['C']; assert C.shape[1]==45 and np.isfinite(C).all()
    np.testing.assert_array_equal(TALL,pred['t'])
    np.testing.assert_array_equal(TALL,ref['t'])
    assert float(rr[1]['sampled_residual']) <= float(rr[0]['sampled_residual'])*(1+1e-8)+1e-12
    for law in ('fixed','narrow'):
        x=pred['x_'+law]; assert x.shape==(64,500)
        V,L=raw(P,x,fit['assets'].tolist());phi=V@C;L=L@C
        ell,R=make_lift(P,x).fields(TALL)
        Y,U=ref[law+'_Y'],ref[law+'_U']
        assert np.isfinite(Y).all() and np.isfinite(U).all() and (U>=0).all()
        np.testing.assert_allclose(Y[:,0],P.payoff(x),atol=1e-12,rtol=1e-12)
        for row in rr:
            method=row['method']; tr=fit[method+'_trace']; co=fit[method+'_coefficients']
            assert np.max(abs(tr[0]))==0
            z,dz=eval_trajectory(graded_mesh(60),tr,co,TALL)
            u=ell+phi@z; r=phi@dz+L@z+R
            np.testing.assert_allclose(u,pred[law+'__'+method],atol=2e-10,rtol=2e-9)
            np.testing.assert_allclose(u[:,0],P.payoff(x),atol=1e-12,rtol=1e-12)
            vals=project_metrics(Y,U,u,ell,phi,r)
            for key in ('relative_rms','projection_rms','recovery_gap','reference_uncertainty','pythagorean_defect'):
                archive_key=key if law=='fixed' else 'narrow_'+key
                np.testing.assert_allclose(vals[key],float(row[archive_key]),rtol=1e-6 if archive_key == "relative_rms" else 3e-7,atol=3e-12,err_msg=archive_key)
            checked+=1
    print(seed,'PASS: two methods, two evaluation laws',flush=True)
print('Verified',checked,'method/law records, exact maturity, and global objective ordering.')
