"""Optional fixture generator: python generate_fixtures.py /path/to/BRACE-Finance.
Runs the preserved Python methods; no MATLAB output is fabricated.
"""
import sys, os, pathlib
os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
import numpy as np
from scipy.io import savemat
root=pathlib.Path(sys.argv[1]).resolve()
out=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(root/'research/legacy'))
os.chdir(root/'research/legacy')
from models import Model, states
from verify_results11 import raw, deriv
from run_stage13 import make_lift
from run_stage11 import aset
from references import geometric_call
from paper1_core import time_basis
from recover12 import Recovery12
from run_stage15 import free_trajectory
from global18 import Global18
from scipy.special import roots_legendre
from scipy.linalg import norm
from run_stage18 import training
from run_stage15 import basis15, raw_labels, FULL
from run_stage17 import graded_mesh
from audit_trajectory10 import eval_trajectory
# Frozen cross-language SAME coordinates, not cross-library RNG agreement.
for name,d in [('F1',1),('F2',8),('F3',8),('F4',8),('F5',8),('F3',500)]:
    old={'F4':'F5','F5':'F4'}.get(name,name)
    P=Model(old,d);x=states(d,8 if d<100 else 4,9876);ix=aset(P)
    v,l=raw(P,x,ix)
    dd,hh=deriv(P,x,ix)
    t=np.array([.001,.01,.25,1.])
    lift=make_lift(P,x)
    ell,R=lift.fields(t)
    greeks=np.stack([lift.greeks(t,i) for i in ix],axis=2) # N,T,assets,2 normalized spot
    path=out/f'{name}_{d}D.mat'
    record=dict(x=x,t=t,assets=np.array(ix)+1,V=v,L=l,D=dd,H=hh,ell=ell,R=R,payoff=P.payoff(x),delta=greeks[...,0],gamma=greeks[...,1]/P.K0,C=P.C,b=P.b,K=P.strike)
    if name in ('F1','F2'):
        record['reference']=np.column_stack([geometric_call(P,x,s) for s in t])
    savemat(path,record,do_compression=True,oned_as='row')
    print('fixture',path.name,v.shape,flush=True)
# Actual published 1D fit, on the same 1024-row design. Reference-free fit not required by fixture reader.
P=Model('F1',1);seed=31021
x=training(P,seed);ix=aset(P);v,l=raw(P,x,ix)
xs=states(P.d,128,seed+1330000);vs,ls=raw(P,xs,ix)
C,_=basis15(P,x,v,l,xs,vs,ls,len(ix),raw_labels(P,xs),FULL)
mesh=graded_mesh(60);sol=Recovery12(v@C,l@C,np.ones(len(v)),mesh,6)
tt=(mesh[:-1,None]+np.diff(mesh)[:,None]*sol.q).ravel();F=-make_lift(P,x).fields(tt)[1]
force=np.array([sol.Q.T@(sol.sw[:,None]*f) for f in F.reshape(len(x),60,14).transpose(1,0,2)])
tr,co=free_trajectory(sol,force)
global_sol=Global18(v@C,l@C,np.ones(len(v)),mesh,6)
force_global=np.array([global_sol.Q.T@(global_sol.sw[:,None]*f) for f in F.reshape(len(x),60,14).transpose(1,0,2)])
gt,gc=global_sol.solve(force_global)
t=np.array([0,.001,.01,.05,.25,.5,1.]);xq=states(1,64,seed+1350000);vq,lq=raw(P,xq,ix)
z,dz=eval_trajectory(mesh,tr,co,t);zg,dzg=eval_trajectory(mesh,gt,gc,t)
ell=make_lift(P,xq).values(t) if hasattr(make_lift(P,xq),'values') else make_lift(P,xq).fields(t)[0]
savemat(out/'F1_recovery.mat',dict(x=x,xq=xq,t=t,mesh=mesh,V=v@C,L=l@C,C=C,F=F,trace=tr.T,coeff=co.transpose(1,2,0),
   march=ell+vq@C@z,globalPrice=ell+vq@C@zg,phiQ=vq@C,ell=ell,reference=np.column_stack([geometric_call(P,xq,s) for s in t])),do_compression=True)
print('fixture F1_recovery.mat',flush=True)
