"""Recompute analytic selected-asset Greek trajectories and scoring."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import argparse,csv
import numpy as np
from numpy.testing import assert_allclose
from models import Model,states
from stress9 import stress_states
from verify_results11 import deriv
from verify_results13 import check_dict
from shape10 import spot_derivatives,lift_greeks,shape_metrics
from run_stage13 import make_lift
from audit_trajectory10 import eval_trajectory
from run_stage6 import rms
from greeks7 import max_factor_greeks
from collective7 import conditional_collective

def main():
    a=argparse.ArgumentParser();a.add_argument('--folder',type=Path,default=Path('stage14_results/greeks'));a.add_argument('--root',type=Path,default=Path('stage14_results/main'));p=a.parse_args()
    rows=list(csv.DictReader(open(p.folder/'records.csv')));shape=list(csv.DictReader(open(p.folder/'shape.csv')));n=0;nr=0
    for path in sorted(p.folder.glob('*_pred.npz')):
        stem,law=path.name.removesuffix('_pred.npz').rsplit('_',1)
        case,d,seed=stem.split('_');P=Model(case,int(d[1:]));seed=int(seed)
        f=np.load(p.root/(stem+'_fit.npz'));v=np.load(path);ref=np.load(path.with_name(path.name.replace('_pred.npz','_ref.npz')))
        x=v['x'];t=v['t'];assets=v['assets'].tolist();ix=f['assets'].tolist();sel=[ix.index(i) for i in assets];count=32 if P.d>=100 else 16
        assert np.array_equal(x,states(P.d,count,seed+1450000) if law=='fixed' else stress_states(P,count,seed+1460000))
        assert np.array_equal(x,ref['x']);Y=ref['Y'];U=ref['U']
        # Independently reproduce reference on two states, all selected assets
        # at each audit time. Uses same reference seed, no fitting.
        for j,i in enumerate(assets):
            for k,t0 in enumerate(t):
                if case=='F4':y=max_factor_greeks(P,x[:2],t0,i,64,96);u=abs(y-max_factor_greeks(P,x[:2],t0,i,32,64))
                else:y,u=conditional_collective(P,x[:2],t0,2**14,4,seed+1470000,asset=i)
                assert_allclose(y,Y[:2,j,k],rtol=5e-8,atol=1e-10)
                assert_allclose(u,U[:2,j,k],rtol=2e-5,atol=1e-10);nr+=1
        dv,hv=deriv(P,x,ix);ed,eg=lift_greeks(make_lift(P,x),t,ix)
        for m in [k for k in v.files if k.endswith(('_free','_gate','_budget'))]:
            C=f[m.split('_')[0]+'_C'];z,_=eval_trajectory(f['mesh'],f[m+'_trace'],f[m+'_coefficients'],t)
            D,G=spot_derivatives(x,ix,dv@(C@z),hv@(C@z));D+=ed;G+=eg
            pred=np.stack((D[:,sel,:],G[:,sel,:]),axis=-1)
            assert_allclose(pred,v[m],rtol=1e-8,atol=1e-10)
            filt=lambda r:r['case']==case and int(r['d'])==P.d and int(r['seed'])==seed and r['law']==law and r['method']==m
            rr=next(r for r in shape if filt(r));check_dict(rr,shape_metrics(P,x,t,assets,pred[...,0],pred[...,1]))
            for j,i in enumerate(assets):
                for k,t0 in enumerate(t):
                    rr=next(r for r in rows if filt(r) and int(r['asset'])==i and float(r['tau'])==t0)
                    den=np.maximum(np.sqrt(np.mean(Y[:,j,k]**2,axis=0)),1e-300);err=np.sqrt(np.mean((pred[:,j,k]-Y[:,j,k])**2,axis=0))/den;unc=np.sqrt(np.mean(U[:,j,k]**2,axis=0))/den
                    check_dict(rr,dict(delta_rms=err[0],gamma_rms=err[1],delta_uncertainty=unc[0],gamma_uncertainty=unc[1],delta_abs_rms=rms(pred[:,j,k,0]-Y[:,j,k,0]),gamma_abs_rms=rms(pred[:,j,k,1]-Y[:,j,k,1])));n+=1
    assert n==len(rows),(n,len(rows))
    print('Verified Greek rows and reference subset checks:',n,nr)
if __name__=='__main__':main()
