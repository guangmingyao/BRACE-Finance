"""Mathematical and experimental-control tests, no reference prices."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import unittest
import numpy as np
from scipy.special import ndtr
from numpy.testing import assert_allclose,assert_array_equal
from models import Model,states
from run_stage13 import make_lift
from run_stage17 import selected_indices,graded_mesh
from recovery8 import mesh8
from recover12 import Recovery12
from paper1_core import time_basis
from stability17 import transfer

class Stage17Tests(unittest.TestCase):
    def test_nested_stratified_rows(self):
        for maxpay in (False,True):
            for transport in (False,True):
                iface=[64]+([8]*4+[32] if maxpay else [16]*4);narrow=[64,64] if maxpay else [128]
                lengths=[512]+iface+narrow+([256] if transport else iface+narrow)
                prev=set()
                for n in (256,512,1024,2048):
                    ids=selected_indices(n,maxpay,transport);self.assertEqual(len(ids),n)
                    self.assertTrue(prev.issubset(set(ids)));prev=set(ids)
                    for a,k in zip(np.cumsum([0]+lengths[:-1]),lengths):
                        if n<=1024:self.assertEqual(np.sum((ids>=a)&(ids<a+k)),n*k//1024)
    def test_mesh_exact_nested(self):
        assert_array_equal(graded_mesh(60),mesh8('dyadic'))
        for a,b in zip((15,30,60),(30,60,120)):assert_array_equal(graded_mesh(a),graded_mesh(b)[::2])
    def test_transfer_matches_single_slab_solve(self):
        rng=np.random.default_rng(14);A=rng.normal(size=(100,7));B=rng.normal(size=(100,7));a=rng.normal(size=7)
        for p in (3,6,9):
            sol=Recovery12(A,B,np.ones(100),np.array([0.,.25,1.]),p)
            for dt in (.25,.75):
                X,U,_=sol.cache[round(dt,15)]
                rhs=(np.sqrt(sol.wt[:,None])*(-sol.B@a[:,None]).T).ravel()
                c=(X@(U.T@rhs)).reshape(p,7).T
                assert_allclose(transfer(sol,dt)@a,a+c@sol.end,rtol=1e-12,atol=1e-12)
    def test_local_maturity_bound(self):
        for case,d in [('F1',1),('F2',8),('F3',8),('F5',100)]:
            P=Model(case,d);x=states(d,32,2829);L=make_lift(P,x);h=P.payoff(x)
            for t in (1e-6,.01,.4):
                v=L.fields([t])[0][:,0]
                bound=abs(np.exp(-P.r*t)-1)*h+np.exp(-P.r*t)*(t*abs(L.B)+np.sqrt(t*L.Q)*np.sqrt(2/np.pi))
                self.assertTrue(np.all(abs(v-h)<=bound+1e-12))
    def test_max_finite_mixture_trace(self):
        P=Model('F4',8);x=states(8,32,1234);L=make_lift(P,x)
        assert_array_equal(L.values([0.])[:,0],P.payoff(x))
        # Near-zero argument must hold at both exercise and switching states.
        v=L.values([1e-10])[:,0]
        self.assertLess(np.max(abs(v-P.payoff(x))),3e-5)
if __name__=='__main__':unittest.main()
