"""Check that the extension preserves baseline and full covariance actions."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import unittest
import numpy as np
from research.robustness import run_robustness as r
from models import Model,states
from cumulant6 import cumulant_jet

class RobustnessTests(unittest.TestCase):
    def test_baseline_and_single_parameter_changes(self):
        p=Model('F3',8);b=r.make_variant('baseline')
        for name in ('vol','div','C','rho','b','w'):
            np.testing.assert_array_equal(getattr(p,name),getattr(b,name))
        self.assertEqual(p.strike,b.strike)
        for name,(K,s,rho) in r.CONFIGS.items():
            b=r.make_variant(name)
            self.assertEqual(b.strike,K)
            np.testing.assert_allclose(b.vol,s*p.vol)
            np.testing.assert_allclose(b.rho,(1-rho)*np.eye(8)+rho*np.ones((8,8)))
            np.testing.assert_allclose(b.b,b.r-b.div-.5*b.vol**2)
            np.testing.assert_allclose(b.C,b.rho*b.vol[:,None]*b.vol[None,:])
            self.assertGreater(np.linalg.eigvalsh(b.C)[0],0.)
            a,v=r.variant_factor(b)
            np.testing.assert_allclose(b.C,np.diag(v)+np.outer(a,a),atol=1e-15,rtol=1e-13)

    def test_grouped_cumulants_match_dense_full_operator(self):
        x=states(8,4,113)
        old=r.grouped7.factor_parts
        r.grouped7.factor_parts=r.variant_factor
        try:
            for name in ('baseline','vol_low','vol_high','corr_low','corr_high'):
                p=r.make_variant(name)
                for t in (.064,1.):
                    g=r.grouped7.grouped_jets(p,x,t)
                    for k in (2,3,4,5):
                        dense=cumulant_jet(p,x,t,k)
                        for attr in ('v','g','a'):
                            np.testing.assert_allclose(getattr(g[k],attr),getattr(dense,attr),rtol=2e-10,atol=1e-14)
        finally:
            r.grouped7.factor_parts=old

if __name__=='__main__':unittest.main()
