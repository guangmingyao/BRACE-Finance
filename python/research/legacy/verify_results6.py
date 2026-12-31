"""Validate frozen primary outputs and independently recompute price errors."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import argparse,csv
from pathlib import Path
import numpy as np
from models import states,Model,TIMES
from run_stage5 import TALL
from numpy.testing import assert_allclose,assert_array_equal

def main():
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,default=Path('stage6_results/main'));a=p.parse_args()
    with (a.input/'records.csv').open() as f:rows=list(csv.DictReader(f))
    with (a.input/'shift_defects.csv').open() as f:shifts=list(csv.DictReader(f))
    assert len({(r['case'],r['seed']) for r in rows})==6
    assert len(shifts)==6*6*3
    assert len({(r['case'],r['seed'],r['method']) for r in rows})==len(rows)
    methods={'stage5','stage5_full','generic_polynomial','local_payoff','enriched_matched','enriched_full',
             'shifted_only','shifted_base','shifted_first_only','enriched_shift_rank','stage5_shift_rank',
             'hybrid_first','hybrid_matched','hybrid_full','hybrid_dyadic','RQMC_256x2','RQMC_4096x2'}
    worst=0.
    for case in ('F4','F5'):
        for seed in (42,142,242):
            rr=[r for r in rows if r['case']==case and int(r['seed'])==seed]
            assert methods.issubset({r['method'] for r in rr})
            if case=='F5': assert 'cumulant4_matched' in {r['method'] for r in rr}
            with np.load(a.input/f'{case}_d8_{seed}.npz') as f:
                x=f['x'];Y=f['Y'];U=f['U'];t=f['t']
                assert_array_equal(x,states(8,256,seed+100000));assert_array_equal(t,TALL)
                assert_allclose(Y[:,0],Model(case,8).payoff(x),atol=1e-14)
                assert np.isfinite(Y).all() and (U>=0).all()
                j=np.searchsorted(t,TIMES[1:])
                for r in rr:
                    pred=f[r['method']];assert pred.shape==Y.shape and np.isfinite(pred).all()
                    e=np.linalg.norm(pred[:,j]-Y[:,j])/np.linalg.norm(Y[:,j])
                    assert_allclose(e,float(r['relative_rms']),atol=1e-14,rtol=1e-10)
                    if r.get('pythagorean_defect'):
                        worst=max(worst,float(r['pythagorean_defect']))
                    assert float(r['total_seconds'])>=0.
                if seed==42:
                    # Stage 5 accuracy and predictions unchanged on the original states.
                    path=Path('results/max/F4_8_42.npz' if case=='F4' else 'results/main/F5_8_42.npz')
                    with np.load(path) as old:
                        assert_array_equal(old['x'],x);assert_array_equal(old['t'],t)
                        assert_allclose(f['stage5'],old['uniform64'],rtol=2e-7,atol=2e-9)
                print(case,seed,'verified',len(rr),'methods')
    assert worst<1e-4, worst
    print('Maximum relative Pythagorean defect:',worst)
    print('Verified',len(rows),'primary records and',len(shifts),'shift/power diagnostics.')
if __name__=='__main__':main()
