"""Independent post-selection residual audit on fresh scrambled laws and
higher quadrature order. These are never used in fitting or screen selection.
Report violations of 10% relative budget on these NEW samples, not conceal them.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import argparse,json
import numpy as np
from models import Model,states
from sampling5 import sample
from recovery8 import quadrature_grid
from lift8 import LocalLift
from maxlift9 import MaxLift
from audit_trajectory10 import eval_trajectory
from verify_results11 import raw
from blend10 import read,load
from mix11 import residual_gram
from run_stage6 import write_csv
ROOT=Path('stage11_results')
def main():
    pa=argparse.ArgumentParser();pa.add_argument('--groups',nargs='+',default=['f5','f4','regression','scale_50','scale_100']);pa.add_argument('--output',type=Path,default=ROOT/'residual_audit');args=pa.parse_args();args.output.mkdir(exist_ok=True);out=[]
    for group in args.groups:
        folder=ROOT/group;rows=read(folder/'records.csv');cfg=json.loads((folder/'settings.json').read_text());keys=list(dict.fromkeys((r['case'],r['d'],r['seed']) for r in rows))
        for case,d,seed in keys:
            P=Model(case,int(d));s=int(seed);stem=f'{case}_d{d}_{seed}';tr=load(folder/('trajectory_'+stem+'.npz'));co=load(folder/('coeff_'+stem+'.npz'));C=co['price_dense_C'];ix=co['assets'].tolist();mesh=tr['price_dense_mesh'];qt,qw=quadrature_grid(mesh,9)
            methods=[r['method'] for r in rows if (r['case'],r['d'],r['seed'])==(case,d,seed)]
            grams=[]
            for law,offset in [('uniform',550000),('transport',560000)]:
                x,_=sample(P,128,s+offset,law);V,L=raw(P,x,ix);ell=MaxLift(P,x,cfg['max_order']) if case=='F4' else LocalLift(P,x);R=ell.fields(qt)[1]
                rr=[]
                for m in methods:
                    z,dz=eval_trajectory(mesh,tr[m+'_trace'],tr[m+'_coefficients'],qt);v=V@C@dz+L@C@z+R
                    rr.append((v*np.sqrt(qw[None,:]/len(x))).ravel())
                G=residual_gram(rr);grams.append(G);base=np.sqrt(G[0,0])
                for k,m in enumerate(methods):
                    r=np.sqrt(G[k,k]);out.append(dict(case=case,d=d,seed=seed,method=m,law=law,points=len(x),quadrature_order=9,
                         audit_residual=r,baseline_residual=base,ratio=r/max(base,1e-300),over_10pct=bool(r>base*1.1+1e-12)))
                print(stem,law,'global ratios',*[f'{np.sqrt(G[methods.index(m),methods.index(m)])/max(base,1e-300):.5g}' for m in ['global_screened','global_coverage']],flush=True)
            np.savez_compressed(args.output/f'{stem}.npz',methods=np.array(methods),grams=np.array(grams),laws=np.array(['uniform','transport']),points=128,quadrature_order=9)
            write_csv(args.output/'records.csv',out)
    print('Audited',len(out),'out-of-screen residual rows.')
if __name__=='__main__':main()
