"""Verify new F3 500D, serial scaling, temporal and robustness evidence."""
from pathlib import Path
import subprocess,sys,os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parents[1]
N=R/'research/numerical_analysis'
B=R/'research/robustness'
def eq(a,b):np.testing.assert_allclose(a,b,atol=2e-12,rtol=1e-8)
def main():
    subprocess.run([sys.executable,str(N/'validation500/verify_500d.py'),str(R)],check=True)
    for seed in (31021,31031,31041):
        stem=f'F3_d500_{seed}'
        p=N/'validation500'
        with np.load(p/(stem+'_reference.npz')) as a,np.load(p/(stem+'_reused_reference_p16.npz')) as b:
            for k in a.files:eq(a[k],b[k])
    a=pd.read_csv(N/'results/scaling_records.csv');b=pd.read_csv(N/'results/scaling_summary.csv')
    assert len(a)==9 and (a.states==64).all() and (a.times==9).all()
    assert a.max_replay_abs.max()<2e-10
    eq(a.total_seconds,a.setup_seconds+a.online_seconds)
    for row in b.to_dict('records'):
        z=a[a.dimension==row['dimension']]
        assert len(z)==3
        for k in ('setup_seconds','online_seconds','total_seconds'):
            eq(z[k].median(),row[k+'_median']);eq(z[k].max(),row[k+'_max'])
    for folder in ('temporal','temporal_sequential'):
        d=N/folder;a=pd.read_csv(d/'temporal_diagnostic.csv')
        assert len(a)==12
        with np.load(d/'temporal_fine_reference.npz') as f:
            l2=lambda v:np.sqrt(np.mean(np.sum(v*v*f['weights'][None,:],axis=1)))
            eq(l2(f['price_fine']-f['price_coarse_fine'])/l2(f['analytical']),a.fine_reference_change)
        for _,s in a.groupby('degree'):
            eq(np.log2(s.temporal_difference.values[:-1]/s.temporal_difference.values[1:]),s.observed_slope.values[1:])
    print('Verified 500D reference agreement, nine scaling records and both temporal fine-reference differences/slopes.',flush=True)
    subprocess.run([sys.executable,str(B/'verify_robustness.py')],check=True)
    sys.path.insert(0,str(B))
    from summarize import summary
    trials,sm=summary(B/'records')
    pd.testing.assert_frame_equal(trials,pd.read_csv(B/'robustness_trials.csv'),check_exact=False,rtol=1e-9,atol=1e-14)
    pd.testing.assert_frame_equal(sm,pd.read_csv(B/'robustness_summary.csv'),check_exact=False,rtol=1e-9,atol=1e-14)
    print('Verified both robustness summary tables.')
if __name__=='__main__':main()
