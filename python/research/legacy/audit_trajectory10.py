"""Recompute all sampled price/Greek inequalities from saved slab coefficients.
Also checks incoming/outgoing coefficient traces and arbitrary-time interpolation.
No price references enter the audit. Regenerates reproducible spatial guards.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np
from numpy.testing import assert_allclose
from models import Model
from sampling5 import sample
from paper1_core import time_basis
from diag10 import raw_diag,anchors
from shape10 import ConstraintData
from recover10 import BASE,DENSE,AUDIT,time_cache
from lift8 import LocalLift
from blend10 import read,load,raw_values,weight
from run_stage6 import write_csv

def eval_trajectory(mesh,trace,coeff,t):
    # Right-continuous slab index; values agree at interface by construction.
    t=np.asarray(t);j=np.clip(np.searchsorted(mesh,t,side='right')-1,0,len(mesh)-2)
    z=np.empty((trace.shape[1],len(t)));dz=z.copy()
    for k in np.unique(j):
        ix=j==k;dt=mesh[k+1]-mesh[k];T,D=time_basis((t[ix]-mesh[k])/dt,coeff.shape[-1])
        z[:,ix]=trace[k,:,None]+coeff[k]@T.T;dz[:,ix]=coeff[k]@D.T/dt
    return z,dz

def main():
    root=Path('stage10_results/continuous_audit');P=Model('F5',8);seed=42;stem='F5_d8_42'
    a=load(root/f'trajectory_{stem}.npz');c=load(root/f'coeff_{stem}.npz')
    ix=list(c['assets']);xp,_=sample(P,512,seed+400000,'interface');xh,_=sample(P,64,seed+430000,'interface')
    V=raw_values(P,xp,ix);v,D,H=raw_diag(P,xh,ix);va,la,da,ha=anchors(P,xh,ix);D=np.concatenate((D,da),axis=-1);H=np.concatenate((H,ha),axis=-1)
    mesh=a['shape_dense_mesh'];C=c['shape_dense_C'];data=ConstraintData(P,xp,V@C,LocalLift(P,xp),xh,D@C,H@C,LocalLift(P,xh),ix,time_cache(mesh))
    rr=read(root/'records.csv');logs=read(root/'slabs.csv');result=[]
    for m in ('anchor_price_dense','shape_coarse','shape_dense','residual_budget_blend'):
        if m=='residual_budget_blend':
            price='anchor_price_dense';shape='shape_dense'
            rp,rs=[float(next(r['independent_residual_score'] for r in rr if r['method']==k)) for k in (price,shape)]
            alpha=weight(rp,rs);trace=(1-alpha)*a[price+'_trace']+alpha*a[shape+'_trace'];coef=(1-alpha)*a[price+'_coefficients']+alpha*a[shape+'_coefficients']
            expected=(1-alpha)*c[price+'_Z']+alpha*c[shape+'_Z']
        else:trace=a[m+'_trace'];coef=a[m+'_coefficients'];expected=c[m+'_Z']
        T,_=time_basis(np.array([1.]),coef.shape[-1]);end=trace+np.einsum('srp,p->sr',coef,T[0])
        defect=float(np.max(abs(end[:-1]-trace[1:])))
        assert defect<1e-11;assert_allclose(trace[0],0,atol=1e-12)
        z,dz=eval_trajectory(mesh,trace,coef,c['t']);assert_allclose(z,expected,atol=1e-10)
        tc=BASE if m=='shape_coarse' else DENSE
        for j,(l,r) in enumerate(zip(mesh[:-1],mesh[1:])):
            record=dict(method=m,slab=j,trace_max_defect=defect)
            for tag,q in [('enforced',tc),('audit',AUDIT)]:
                times=l+(r-l)*q;T,_=time_basis(q,coef.shape[-1]);zz=trace[j,:,None]+coef[j]@T.T
                gap=np.maximum(data.rhs(times)-data.A@zz,0)
                for k in range(4):
                    v=gap[data.groups==k];vmax=float(v.max());frac=float(np.mean(v>1e-7));record[f'{tag}_max_{k}']=vmax;record[f'{tag}_fraction_{k}']=frac
                    if m!='residual_budget_blend':
                        log=next(x for x in logs if x['method']==m and int(x['slab'])==j)
                        assert_allclose(vmax,float(log[f'{tag}_max_{k}']),atol=2e-10,rtol=1e-7)
                        assert_allclose(frac,float(log[f'{tag}_fraction_{k}']),atol=1e-9)
                if tag=='enforced':assert gap[data.groups==0].max()<1e-9
            result.append(record)
        print(m,'continuous interface defect',defect,'price enforced max',max(v['enforced_max_0'] for v in result if v['method']==m))
    write_csv(root/'independent_guard_audit.csv',result)
    print('Verified',len(result),'slabs, exact carried trace, price/shape guard margins, and arbitrary-time coefficient reconstruction.')
if __name__=='__main__':main()
