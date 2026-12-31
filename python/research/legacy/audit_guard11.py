"""Independent reconstruction of actual dense-price and shape-guard margins.

By default audit all main groups. This regenerates spatial guard pools,
the analytic basis derivatives and model-provided bounds, never price labels.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import argparse,json,copy
import numpy as np
from numpy.testing import assert_allclose
from models import Model
from sampling5 import sample
from shape10 import ConstraintData
from lift8 import LocalLift
from maxlift9 import MaxLift
from paper1_core import time_basis
from recover10 import DENSE,AUDIT,time_cache
from verify_results11 import raw,deriv
from blend10 import read,load
from run_stage6 import write_csv
ROOT=Path('stage11_results')
def main():
    pa=argparse.ArgumentParser();pa.add_argument('--groups',nargs='+',default=['f5','f4','regression','scale_50','scale_100']);pa.add_argument('--output',type=Path,default=ROOT/'guard_verification.csv');args=pa.parse_args();out=[]
    for group in args.groups:
        folder=ROOT/group;rows=read(folder/'records.csv');slabs=read(folder/'slabs.csv');cfg=json.loads((folder/'settings.json').read_text());keys=list(dict.fromkeys((r['case'],r['d'],r['seed']) for r in rows))
        for case,d,seed in keys:
            P=Model(case,int(d));s=int(seed);stem=f'{case}_d{d}_{seed}'
            co=load(folder/('coeff_'+stem+'.npz'));tr=load(folder/('trajectory_'+stem+'.npz'));C=co['price_dense_C'];ix=co['assets'].tolist()
            sampler='interface-tie' if case=='F4' else 'interface';xp,_=sample(P,cfg['price_guards'],s+400000,sampler)
            x1,_=sample(P,cfg['shape_guards'],s+430000,sampler);x2,_=sample(P,cfg['shape_guards'],s+431000,sampler);xh=np.vstack((x1,x2))
            V,L=raw(P,xp,ix);D,H=deriv(P,xh,ix);mk=lambda y:MaxLift(P,y,cfg['max_order']) if case=='F4' else LocalLift(P,y)
            mesh=tr['price_dense_mesh'];data=ConstraintData(P,xp,V@C,mk(xp),xh,D@C,H@C,mk(xh),ix,time_cache(mesh))
            ids=np.r_[np.flatnonzero(data.groups==0),*[np.flatnonzero(data.groups==k)[:cfg['shape_guards']*len(ix)] for k in (1,2,3)]]
            fixed=copy.copy(data);fixed.A=data.A[ids];fixed.b=data.b[ids];fixed.groups=data.groups[ids]
            for row in [r for r in rows if (r['case'],r['d'],r['seed'])==(case,d,seed)]:
                m=row['method'];dat=data if int(row['shape_guards'])==2*cfg['shape_guards'] else fixed;logs=[r for r in slabs if all(r[k]==row[k] for k in ('case','d','seed','method'))]
                a=tr[m+'_trace'];c=tr[m+'_coefficients'];mx=0.;md=0.
                for j,(l,h) in enumerate(zip(mesh[:-1],mesh[1:])):
                    rec=dict(group=group,case=case,d=d,seed=seed,method=m,slab=j)
                    for tag,q in (('enforced',DENSE),('audit',AUDIT)):
                        T,_=time_basis(q,6);gap=np.maximum(dat.rhs(l+q*(h-l))-dat.A@(a[j,:,None]+c[j]@T.T),0)
                        for k in range(4):
                            v=gap[dat.groups==k];vmax=float(v.max(initial=0));frac=float(np.mean(v>cfg['tol']))
                            assert_allclose(vmax,float(logs[j][f'{tag}_max_{k}']),rtol=2e-7,atol=2e-9)
                            assert_allclose(frac,float(logs[j][f'{tag}_fraction_{k}']),atol=1e-8)
                            rec[f'{tag}_max_{k}']=vmax;rec[f'{tag}_fraction_{k}']=frac
                            if k==0 and tag=='enforced':assert vmax<=1e-9
                    out.append(rec)
                print(group,stem,m,'dense price max',max(z['enforced_max_0'] for z in out[-60:]),flush=True)
            write_csv(args.output,out)
    print('Independently checked',len(out),'actual guard slabs.')
if __name__=='__main__':main()
