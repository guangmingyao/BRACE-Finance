"""Independent numerical sanity checks of the manuscript mathematics."""
import unittest
import numpy as np
from numpy.testing import assert_allclose
from scipy.integrate import quad
from models import Model
from collective7 import direction
from sampling5 import domination_constant

class TestManuscriptIdentities(unittest.TestCase):
    def test_gaussian_domination_maximizer(self):
        P=Model('F5',8); S=.04*(np.eye(P.d)+np.ones((P.d,P.d)))
        s=.3; A=S+s*P.C; H=(P.T-s)*P.C; B=A+H; d=(P.T-s)*P.b
        y=-A@np.linalg.solve(H,d)
        def logratio(y):
            return .5*(np.linalg.slogdet(B)[1]-np.linalg.slogdet(A)[1] + (y-d)@np.linalg.solve(B,y-d)-y@np.linalg.solve(A,y))
        exact=.5*(np.linalg.slogdet(B)[1]-np.linalg.slogdet(A)[1]+d@np.linalg.solve(H,d))
        assert_allclose(logratio(y),exact,rtol=1e-12)
        self.assertLessEqual(exact,np.log(domination_constant(P)))
        for z in np.random.default_rng(44).normal(size=(100,P.d)):
            self.assertLessEqual(logratio(z),exact+1e-12)

    def test_sign_aligned_conditioning(self):
        for case,d in [('F3',8),('F5',8),('F5',100)]:
            P=Model(case,d); k,F=direction(P)
            w=P.w if case=='F3' else P.signed_w
            a=k*np.sign(w)
            assert_allclose(F@F.T+np.outer(a,a),P.C,rtol=1e-12,atol=1e-12)
            self.assertEqual(np.linalg.matrix_rank(F),d-1)
            self.assertGreater(k,0)

    def test_duhamel_exponential(self):
        P=Model('F5',8); v=np.linspace(-.2,.3,P.d)
        lam=P.r-P.b@v-.5*v@P.C@v
        # e(t,x)=t exp(v'x), so R=(1+t lambda) exp(v'x).
        for t in [.001,.1,1.]:
            actual=quad(lambda s:np.exp(-(t-s)*lam)*(1+s*lam),0,t)[0]
            assert_allclose(actual,t,rtol=1e-13)

    def test_projection_decomposition(self):
        rng=np.random.default_rng(16); V=rng.normal(size=(64,12)); Y=rng.normal(size=(64,5))
        Q,_=np.linalg.qr(V); proj=Q@(Q.T@Y); fit=V@rng.normal(size=(12,5))
        assert_allclose(np.linalg.norm(Y-fit)**2,np.linalg.norm(Y-proj)**2+np.linalg.norm(proj-fit)**2,rtol=1e-13)

if __name__=='__main__':unittest.main()
