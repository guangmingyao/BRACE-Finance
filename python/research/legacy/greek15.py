"""Paired hindsight Greek audit: use exact Stage14 independent grids/refs.
Only frozen Stage15 primary fits; never influence the fit. No new ref cost."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import numpy as np
from models import Model,states
from stress9 import stress_states
from verify_results11 import deriv
from shape10 import spot_derivatives,lift_greeks,shape_metrics
from run_stage13 import make_lift
from audit_trajectory10 import eval_trajectory
from run_stage6 import write_csv
from greek14 import GT

def main():
    out=Path('stage15_results/greeks');out.mkdir(exist_ok=True);rows=[]
    for path in sorted(Path('stage15_results/primary').glob('*_fit.npz')):
        stem=path.name.removesuffix('_fit.npz');case,d,seed=stem.split('_');P=Model(case,int(d[1:]));seed=int(seed)
        root=Path('stage14_results')/('greeks100' if P.d==100 else 'greeks_other')
        with np.load(path) as f:
            ix=f['assets'].tolist();assets=[0,P.d-1] if P.case=='F5' else [0];sel=[ix.index(i) for i in assets]
            methods=[m for m in ('fixed_full','fixed_no5','fixed_shallow','fixed_noanchors','fixed_transport','fixed_lean') if m+'_C' in f]
            count=32 if P.d>=100 else 16
            for law,x in [('fixed',states(P.d,count,seed+1450000)),('narrow',stress_states(P,count,seed+1460000))]:
                dv,hv=deriv(P,x,ix);ed,eg=lift_greeks(make_lift(P,x),GT,ix);pred={}
                for m in methods:
                    z,_=eval_trajectory(f['mesh'],f[m+'_trace'],f[m+'_coefficients'],GT)
                    D,G=spot_derivatives(x,ix,dv@(f[m+'_C']@z),hv@(f[m+'_C']@z));D+=ed;G+=eg
                    pred[m]=np.stack((D[:,sel,:],G[:,sel,:]),axis=-1)
                np.savez_compressed(out/(stem+'_'+law+'_pred.npz'),x=x,t=GT,assets=assets,**pred)
                with np.load(root/(stem+'_'+law+'_ref.npz')) as ref:
                    np.testing.assert_array_equal(x,ref['x']);np.testing.assert_array_equal(GT,ref['t']);np.testing.assert_array_equal(assets,ref['assets'])
                    Y,U=ref['Y'],ref['U']
                for m,v in pred.items():
                    for j,i in enumerate(assets):
                        for k,t in enumerate(GT):
                            den=np.maximum(np.sqrt(np.mean(Y[:,j,k,:]**2,axis=0)),1e-300)
                            e=np.sqrt(np.mean((v[:,j,k,:]-Y[:,j,k,:])**2,axis=0))/den
                            u=np.sqrt(np.mean(U[:,j,k,:]**2,axis=0))/den
                            rows.append(dict(case=case,d=P.d,seed=seed,law=law,method=m,asset=i,tau=t,n_states=count,delta_rms=e[0],gamma_rms=e[1],delta_uncertainty=u[0],gamma_uncertainty=u[1]))
            print(stem,'Greek audit',flush=True)
    write_csv(out/'records.csv',rows)
if __name__=='__main__':main()
