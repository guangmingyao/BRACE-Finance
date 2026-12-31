"""Independent manufactured tests for all-interval and endpoint control."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import unittest
import numpy as np
from numpy.testing import assert_allclose
from scipy import linalg as la
from recover13 import Recovery13
from stabilize14 import Stabilizer14,interval_growth
from audit_trajectory10 import eval_trajectory

class Stage14Tests(unittest.TestCase):
    def test_all_intervals_catch_hidden_transient(self):
        a=np.diag([.001,1.]);b=np.diag([100.,1.])
        p,ij,pref,_,_=interval_growth([a,b])
        self.assertEqual(ij,(1,2));assert_allclose(p,2);assert_allclose(pref,0)
    def test_rescaled_product_overflow_safe(self):
        p,ij,_,_,_=interval_growth([np.eye(2)*1e10]*40)
        assert_allclose(p,400,atol=1e-10);self.assertEqual(ij,(0,40))
    def test_early_rejection(self):
        z=interval_growth([np.eye(2)*2]*8,stop=10)
        self.assertGreater(z[0],1);self.assertLess(len(z[-1]),36)
    def fixture(self,lam=0.,r=1):
        V=np.ones((8,1)) if r==1 else np.vstack((np.eye(r),np.eye(r),np.eye(r),np.eye(r)))
        L=V*lam if r==1 else V@np.asarray(lam)
        mesh=np.linspace(0.,1.,5);g=np.repeat([0,1],len(V)//2)
        sol=Recovery13(V,L,mesh,g);st=Stabilizer14(sol)
        return sol,st
    def test_identity_gate_preserves_consistent_response(self):
        s,t=self.fixture(.03);self.assertTrue(np.isinf(t.cap))
        f,p=s.prepare_full(lambda x:np.ones((len(s.V),len(x))))
        guard=np.ones((2,1));bc=np.full((4,2,4),-10.)
        a,c,_=t.solve(f,p,guard,bc,bc,'gate');b,d,_=s.solve(p,guard,bc,bc,np.ones(1))
        assert_allclose(a,b,rtol=1e-10,atol=1e-10);assert_allclose(c,d,rtol=1e-10,atol=1e-10)
        x=np.linspace(0,1,25);z,_=eval_trajectory(s.mesh,a,c,x)
        assert_allclose(z[0],-np.expm1(-.03*x)/.03,atol=1e-10)
    def test_stabilizes_unstable_manufactured_operator(self):
        s,t=self.fixture(-14.);self.assertLessEqual(t.peak,1+1e-9);self.assertGreater(t.raw_peak,1)
        self.assertFalse(np.isinf(t.cap))
    def test_endpoint_lift_is_minimum_residual_coordinate(self):
        s,t=self.fixture(np.array([[.1,1.],[0.,.2]]),2)
        for k,b in t.cache.items():
            X,_,_=s.cache[k];assert_allclose(t.E@b['J'],np.eye(2),atol=1e-11)
            assert_allclose(t.E@b['Xn'],0,atol=1e-11)
            q=la.lstsq(X,b['J'][:,0])[0];n=la.null_space(t.E@X)
            assert_allclose(n.T@q,0,atol=1e-10)
    def test_gate_actual_affine_slope(self):
        s,t=self.fixture(np.array([[-8.,30.],[0.,-5.]]),2)
        k=t.keys[-1];b=t.cache[k];q=t.chosen[k]
        X,U,_=s.cache[k];f=np.arange(len(U))*1e-3
        def endpoint(a):
            c=X@(U.T@f)+b['K']@a
            return a+t.E@(c+b['J']@q['D']@(a+t.E@c))
        a=np.array([.2,.1]);d=np.array([.5,-.3])
        assert_allclose(t.M@(endpoint(a+d)-endpoint(a)),q['Hm']@(t.M@d),atol=1e-9)
    def test_guard_repair_preserves_all_endpoints(self):
        s,t=self.fixture(.1);full,proj=s.prepare_full(lambda x:np.ones((len(s.V),len(x))))
        guard=np.ones((2,1));bc=np.full((4,2,4),.2);ba=bc.copy()
        a,c,_=t.solve(full,proj,guard,bc,ba,'gate')
        aa,cc,logs=t.solve(full,proj,guard,bc,ba,'gate_budget')
        assert_allclose(a,aa,atol=1e-9);assert_allclose(a+c@s.end,aa+cc@s.end,atol=1e-9)
        for q in logs:
            self.assertLess(q['guard_endpoint_defect'],1e-8)
            self.assertLessEqual(q['accepted_law0'],1.1*q['free_law0']+1e-10)
    def test_causal_gate_exact_interval_control(self):
        from causal14 import Causal14
        s,_=self.fixture(np.array([[-8.,30.],[0.,-5.]]),2)
        t=Causal14(s)
        self.assertLessEqual(t.peak,1+1e-9)
        self.assertGreater(t.diagnostics()['changed_slabs'],0)
        for j,k in enumerate(t.keys):
            H=t.M@(np.eye(s.r)+t.E@t.selected(j,k)['K'])@t.Mi
            assert_allclose(H,t.selected(j,k)['Hm'],atol=1e-10)
    def test_causal_gate_leaves_safe_operator_alone(self):
        from causal14 import Causal14
        s,_=self.fixture(.1);t=Causal14(s)
        self.assertEqual(t.diagnostics()['changed_slabs'],0)
        assert_allclose(t.raw_peak,t.peak)
    def test_no_amplification_increase_when_gate_passes(self):
        s,t=self.fixture(np.array([[.1,.2],[0.,.2]]),2)
        assert np.isinf(t.cap);assert_allclose(t.raw_peak,t.peak)
        for q in t.chosen.values():assert_allclose(q['D'],0)
if __name__=='__main__':unittest.main()
