"""Verify archived price/Greek metrics directly from raw NPZ arrays.
A numerically unstable experimental variant is deliberately retained.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import csv
import numpy as np
from numpy.testing import assert_allclose
from models import Model,TIMES
from run_stage6 import evaluate,TALL,rms
ROOT=Path('stage8_results')
GROUPS=['lift','f4','regression','adaptive','scale_50_interface','scale_50_transport','scale_100_interface','scale_100_transport','direct','max_audit']
def read(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def main():
    n=ng=nproj=0;failures=[];cases=set()
    for g in GROUPS:
        for row in read(ROOT/g/'records.csv'):
            c,d,seed,m=row['case'],int(row['d']),int(row['seed']),row['method'];cases.add(c)
            with np.load(ROOT/g/f'{c}_d{d}_{seed}.npz') as f:
                x,t,Y,U,p=(f[k] for k in ('x','t','Y','U',m))
                assert np.array_equal(t,TALL) and x.shape[1]==d and Y.shape==p.shape
                assert np.isfinite(Y).all() and np.isfinite(U).all() and np.isfinite(p).all()
                assert_allclose(Y[:,0],Model(c,d).payoff(x),rtol=1e-12,atol=1e-14)
                vals=evaluate(Y,U,p)
                for k,v in vals.items():assert_allclose(v,float(row[k]),rtol=2e-12,atol=1e-14,err_msg=f'{g}/{c}/{seed}/{m}/{k}')
                if row.get('projection_rms'):
                    a,b,e=map(float,[row['projection_rms'],row['recovery_gap'],row['relative_rms']])
                    assert abs(a*a+b*b-e*e)/max(e*e,1e-300)<1e-6;nproj+=1
                if row.get('lifted')=='True':assert_allclose(p[:,0],Y[:,0],rtol=1e-12,atol=1e-14)
                if float(row['relative_rms'])>1e6:failures.append((g,d,seed,m))
                if row.get('fine_audit_rms'):
                    a=Path('stage7_results/audit100')/f'F5_d{d}_equicorrelation_{seed}.npz'
                    with np.load(a) as au:
                        assert np.array_equal(au['x'],x)
                        j=np.searchsorted(t,au['t'])
                        assert_allclose(float(row['fine_audit_rms']),rms(p[:,j]-au['Y'])/rms(au['Y']),rtol=1e-12)
                n+=1
        path=ROOT/g/'greeks.csv'
        if path.exists():
            for row in read(path):
                with np.load(ROOT/g/f"greeks_{row['case']}_d{row['d']}_{row['seed']}.npz") as f:
                    i=row['asset'];j=int(np.searchsorted(f['t'],float(row['tau'])))
                    y,u,p=(f[k][:,j] for k in (f'Y_a{i}',f'U_a{i}',f"{row['method']}_a{i}"))
                    for idx,m in enumerate(('delta','gamma')):
                        den=max(rms(y[:,idx]),1e-300)
                        assert_allclose(rms(p[:,idx]-y[:,idx])/den,float(row[f'{m}_relative_rms']),rtol=1e-12,atol=1e-14)
                        assert_allclose(rms(u[:,idx])/den,float(row[f'{m}_reference_uncertainty']),rtol=1e-12,atol=1e-14)
                    ng+=1
    assert cases=={'F1','F2','F3','F4','F5'}
    for row in read(ROOT/'adaptive'/'allocations.csv'):
        aa=np.array(__import__('json').loads(row['allocated']))
        assert aa[0]>=.25 and np.all(aa>=0) and abs(aa.sum()-1)<1e-12
        assert float(row['continuous_second_moment'])<=float(row['fixed_second_moment'])*(1+1e-7)
    print(f'Verified {n} price runs, {ng} Greek records, {nproj} orthogonal projection decompositions, all five maturity payoffs, and fine audits.')
    print('Retained divergent stress results:',failures)
    assert failures==[('adaptive',100,42,'adaptive_equal_budget')]
if __name__=='__main__':main()
