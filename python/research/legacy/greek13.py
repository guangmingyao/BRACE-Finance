"""Independent small-grid selected-asset Greek audit of frozen Stage 13
trajectories, no fitting. Analytic correction derivatives retained."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import argparse
import numpy as np
from models import Model,states
from stress9 import stress_states
from verify_results11 import deriv
from shape10 import spot_derivatives,lift_greeks,shape_metrics
from run_stage13 import make_lift
from audit_trajectory10 import eval_trajectory
from greeks7 import max_factor_greeks,conditional_greeks
from collective7 import conditional_collective
from run_stage6 import rms,write_csv
GT=np.array([.01,.25,1.])

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('stage13_results/main'));p.add_argument('--post',type=Path,default=Path('stage13_results/post_screen'));p.add_argument('--output',type=Path,default=Path('stage13_results/greeks'));a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);rows=[];shape=[]
    for path in sorted(a.root.glob('*_fit.npz')):
        if not path.with_name(path.name.replace('_fit.npz','_records.csv')).exists():continue
        stem=path.name.removesuffix('_fit.npz');case,d,seed=stem.split('_');P=Model(case,int(d[1:]));seed=int(seed)
        f=np.load(path);ix=f['assets'].tolist();assets=[0,P.d-1] if P.case=='F5' else [0];sel=[ix.index(i) for i in assets]
        mesh=f['mesh'];methods=[k.removesuffix('_trace') for k in f.files if k.endswith('_trace')]
        pf=a.post/path.name;q=np.load(pf) if pf.exists() else None
        if q is not None:methods+=[k.removesuffix('_trace') for k in q.files if k.endswith('_trace')]
        tdpath=Path('stage13_results/transport_design')/path.name;td=np.load(tdpath) if tdpath.exists() else None
        if td is not None:methods+=[k.removesuffix('_trace') for k in td.files if k.endswith('_trace')]
        for law,x in [('fixed',states(P.d,8,seed+1450000)),('narrow',stress_states(P,8,seed+1460000))]:
            dv,hv=deriv(P,x,ix);ed,eg=lift_greeks(make_lift(P,x),GT,ix);pred={}
            for m in methods:
                src=q if m.startswith('post_') else td if m.startswith('transport_design') else f;C=src['C'] if src is not f else f[m.split('_')[0]+'_C']
                z,_=eval_trajectory(mesh,src[m+'_trace'],src[m+'_coefficients'],GT)
                D,G=spot_derivatives(x,ix,dv@(C@z),hv@(C@z))
                D+=ed;G+=eg
                a1=D[:,sel,:];a2=G[:,sel,:];pred[m]=np.stack((a1,a2),axis=-1)
                shape.append(dict(case=case,d=P.d,seed=seed,law=law,method=m,**shape_metrics(P,x,GT,assets,a1,a2)))
            # Independent price derivatives after all predictions fixed.
            y=[];u=[]
            for i in assets:
                yy=[];uu=[]
                for t in GT:
                    if P.case=='F4':
                        z=max_factor_greeks(P,x,t,i,64,96);z0=max_factor_greeks(P,x,t,i,32,64);s=abs(z-z0)
                    elif P.case=='F5':z,s=conditional_collective(P,x,t,2**14,4,seed+1470000,asset=i)
                    else:z,s=conditional_greeks(P,x,t,i,2**14,4,seed+1470000)
                    yy.append(z);uu.append(s)
                y.append(np.stack(yy,axis=1));u.append(np.stack(uu,axis=1))
            Y=np.stack(y,axis=1);U=np.stack(u,axis=1)
            for m,v in pred.items():
                for j,i in enumerate(assets):
                    for k,t in enumerate(GT):
                        den=np.maximum(np.sqrt(np.mean(Y[:,j,k,:]**2,axis=0)),1e-300)
                        error=np.sqrt(np.mean((v[:,j,k,:]-Y[:,j,k,:])**2,axis=0))/den
                        uncertainty=np.sqrt(np.mean(U[:,j,k,:]**2,axis=0))/den
                        rows.append(dict(case=case,d=P.d,seed=seed,law=law,method=m,asset=i,tau=t,delta_rms=error[0],gamma_rms=error[1],delta_uncertainty=uncertainty[0],gamma_uncertainty=uncertainty[1],delta_reference_rms=den[0],gamma_reference_rms=den[1],
                          delta_abs_rms=rms(v[:,j,k,0]-Y[:,j,k,0]),gamma_abs_rms=rms(v[:,j,k,1]-Y[:,j,k,1])))
            np.savez_compressed(a.output/(stem+'_'+law+'.npz'),x=x,t=GT,assets=assets,Y=Y,U=U,**pred)
        write_csv(a.output/'records.csv',rows);write_csv(a.output/'shape.csv',shape);print(stem,'Greek audit',flush=True)
if __name__=='__main__':main()
