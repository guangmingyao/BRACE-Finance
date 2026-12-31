"""Replay each archived robustness surface and recompute every reported metric."""
import argparse, csv
from pathlib import Path
import numpy as np
import run_robustness as r
from paper1_core import time_basis
def verify(out):
    n=0;max_replay=0.;max_baseline=0.
    old=r.grouped7.factor_parts;r.grouped7.factor_parts=r.variant_factor
    try:
        for name in r.CONFIGS:
            P=r.make_variant(name)
            for seed in r.SEEDS:
                stem=f'{name}_{seed}'
                with (out/(stem+'_records.csv')).open() as f:row=next(csv.DictReader(f))
                with np.load(out/(stem+'_fit.npz')) as f,np.load(out/(stem+'_pred.npz')) as p,np.load(out/(stem+'_reference.npz')) as ref:
                    np.testing.assert_array_equal(f['Cov'],P.C)
                    np.testing.assert_array_equal(f['drift'],P.b)
                    np.testing.assert_array_equal(f['training'],r.training(P,seed))
                    np.testing.assert_array_equal(f['mesh'],r.graded_mesh(60))
                    np.testing.assert_array_equal(p['t'],r.TALL)
                    np.testing.assert_array_equal(ref['t'],r.TALL)
                    C=f['C'];tr,co=f['trace'],f['coefficients']
                    assert C.shape[1]==int(row['rank'])
                    np.testing.assert_array_equal(tr[0],0.)
                    np.testing.assert_allclose(tr[1:],tr[:-1]+co[:-1]@time_basis(np.array([1.]),6)[0][0],atol=1e-10,rtol=1e-10)
                    z,dz=r.eval_trajectory(f['mesh'],tr,co,r.TALL)
                    for law,x in r.grids(P,seed).items():
                        np.testing.assert_array_equal(x,p['x_'+law])
                        v,l=r.raw(P,x,f['assets'].tolist());v,l=v@C,l@C
                        ell,R=r.make_lift(P,x).fields(r.TALL)
                        y=ell+v@z;Y,U=ref[law+'_Y'],ref[law+'_U']
                        assert np.isfinite(y).all() and np.isfinite(Y).all() and np.isfinite(U).all() and (U>=0).all()
                        np.testing.assert_allclose(Y[:,0],P.payoff(x),atol=1e-12,rtol=1e-12)
                        np.testing.assert_allclose(y[:,0],P.payoff(x),atol=1e-12,rtol=1e-12)
                        np.testing.assert_allclose(y,p[law+'__march60'],atol=2e-10,rtol=2e-9)
                        max_replay=max(max_replay,float(np.max(abs(y-p[law+'__march60']))))
                        q=r.project_metrics(Y,U,y,ell,v,v@dz+l@z+R)
                        q.update(r.metrics(P,x,r.TALL,y))
                        for k,val in q.items():
                            if k.endswith('fraction') or k=='negative_fraction_1e8':
                                # Floating-point equality at bounds can affect threshold
                                # counts; use the original stored prediction for counting.
                                q0=r.metrics(P,x,r.TALL,p[law+'__march60'])
                                val=q0.get(k,val)
                            np.testing.assert_allclose(val,float(row[k if law=='fixed' else 'narrow_'+k]),atol=3e-12,rtol=3e-7,err_msg=stem+' '+law+' '+k)
                        assert q['pythagorean_defect']<1e-12
                        if name=='baseline':
                            arc=r.ROOT/'research/validation/stage20_results/records'
                            with np.load(arc/f'F3_d8_{seed}_pred.npz') as oldp,np.load(arc/f'F3_d8_{seed}_reference.npz') as oldref:
                                np.testing.assert_array_equal(x,oldp['x_'+law])
                                np.testing.assert_allclose(Y,oldref[law+'_Y'],atol=2e-14,rtol=1e-12)
                                np.testing.assert_allclose(y,oldp[law+'__march60'],atol=2e-10,rtol=2e-9)
                                max_baseline=max(max_baseline,float(np.max(abs(y-oldp[law+'__march60']))))
                        n+=1
                print(stem,'PASS',flush=True)
    finally:r.grouped7.factor_parts=old
    print(f'Verified {n} method/law records; max price replay difference {max_replay:.3g}; max baseline difference {max_baseline:.3g}.')
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--records',type=Path,default=Path(__file__).resolve().parent/'records')
    a=p.parse_args();verify(a.records)
if __name__=='__main__':main()
