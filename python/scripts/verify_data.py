"""Verify packaged numerical records against prediction/reference arrays, without fitting."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys
from pathlib import Path
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(R));from brace_finance import legacy_modules,LEGACY_TO_PAPER
legacy_modules()
from models import Model,TIMES
from run_stage6 import TALL,evaluate
from experiment22 import metrics,check
L=R/'research/legacy'
V=R/'research/validation/stage20_results'
C=R/'research/comparisons/results'
def eq(a,b):np.testing.assert_allclose(a,b,atol=2e-12,rtol=1e-8)
def archive(root):
    count=0
    for rec in sorted(root.glob('*_records.csv')):
        stem=rec.name.removesuffix('_records.csv')
        with np.load(root/(stem+'_pred.npz')) as p,np.load(root/(stem+'_reference.npz')) as r:
            data=pd.read_csv(rec);m=Model(data.case.iloc[0],int(data.d.iloc[0]))
            np.testing.assert_array_equal(p['t'],TALL)
            with np.load(root/(stem+'_fit.npz')) as f:
                for row in data.to_dict('records'):
                    method=row['method'];tr=f[method+'_trace'];co=f[method+'_coefficients']
                    assert f['C'].shape[1]==row['rank']
                    eq(tr[0],0)
                    from paper1_core import time_basis
                    eq(tr[1:],tr[:-1]+co[:-1]@time_basis(np.array([1.]),6)[0][0])
                    for law,prefix in [('fixed',''),('narrow','narrow_')]:
                        y=p[law+'__'+method];Y=r[law+'_Y'];U=r[law+'_U']
                        assert np.isfinite(y).all() and np.isfinite(Y).all() and np.all(U>=0)
                        eq(y[:,0],m.payoff(p['x_'+law]))
                        for k,v in evaluate(Y,U,y).items():eq(v,row[prefix+k])
                        err=row[prefix+'relative_rms'];pr=row[prefix+'projection_rms'];re=row[prefix+'recovery_gap']
                        eq(abs(err**2-pr**2-re**2),row[prefix+'pythagorean_defect'])
                    count+=1
            if 'solver' in data:
                for j in data.slabs.unique():
                    z=data[data.slabs==j].set_index('method').sampled_residual
                    if f'global{j}' in z:assert z[f'global{j}']<=z[f'march{j}']*(1+1e-8)+1e-12
    return count
def comparison():
    check();count=0
    for rec in sorted(C.glob('F*_d*_*.csv')):
        stem=rec.stem
        with np.load(C/(stem+'_pred.npz')) as p,np.load(C/(stem+'_ref.npz')) as r:
            rows=pd.read_csv(rec)
            P=Model(rows.case.iloc[0],int(rows.d.iloc[0]));eq(r['trace'],np.stack([P.payoff(x) for x in p['x']]))
            for row in rows.to_dict('records'):
                k=row['batches'];n=row['method']
                for a,b in metrics(p[n][:k],r['Y'][:k],r['U'][:k],p[n+'_trace'][:k],r['trace'][:k]).items():eq(b,row[a])
                eq(row['total_s'],row['offline_s']+row['online_cumulative_s'])
                count+=1
    return count
def main():
    a=archive(V/'records');assert a==30
    b=archive(L/'stage18_results/records')
    c=comparison();assert c==78
    pub=pd.read_csv(R/'examples/F4_signed_spread/results/published_six_seed_errors.csv')
    complete=[]
    for row in pub.to_dict('records'):
        f=L/'stage18_results/records'/f"F5_d100_{int(row['seed'])}_records.csv"
        if f.exists():
            z=pd.read_csv(f).set_index('method').relative_rms
            for method in z.index:
                # Original table values are rounded to three significant digits.
                np.testing.assert_allclose(z[method],row[method],rtol=.006,atol=1e-10)
            complete.append(int(row['seed']))
    sr=L/'stage18_results/serial'
    serial_count=0
    for file in sorted(sr.glob('*.csv')):
        stem=file.stem
        with np.load(sr/(stem+'_pred.npz')) as p,np.load(L/'stage18_results/records'/(stem+'_reference.npz')) as r:
            for row in pd.read_csv(file).to_dict('records'):
                for key,val in evaluate(r['fixed_Y'],r['fixed_U'],p[row['method']]).items():eq(val,row[key])
                eq(row['total_seconds'],row['offline_seconds']+row['online_seconds'])
                serial_count+=1
    if serial_count:
        assert serial_count==36
        print('Verified 36 newly timed Stage18 direct/PDE serial comparison records.')
    for p in (R/'examples').glob('*/results/*.csv'):
        x=pd.read_csv(p);assert all(x.case==p.parent.parent.name[:2]);assert all(x.legacy_case.map(LEGACY_TO_PAPER)==x.case)
    print(f'Validated {a} archived validation fits, {b} regenerated stability fits, {c} archived comparison rows.')
    print('Replayed 100D spread rows matching historically printed accuracy:',complete)
    print('All public CSV benchmark mappings are consistent.')
if __name__=='__main__':main()
