"""Stage 5 checks: exact strike roots, density weighting, Gaussian domination,
uniform regression, time-continuity and sampled positivity."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import unittest
import numpy as np
from numpy.testing import assert_allclose
from scipy.stats import multivariate_normal
from models import Model,states
from sampling5 import direction,conditional_parameters,sample,domination_constant
from recovery5 import solve
from paper1_core import strong

class Stage5Tests(unittest.TestCase):
    def test_exact_interface_root(self):
        for case in ('F1','F2','F3','F4','F5'):
            P=Model(case,1 if case=='F1' else 8,'signed')
            x=states(P.d,128,77);v,u=direction(P);y=x-(x@v)[:,None]*u
            for s in (.0005,.5):
                z,width=conditional_parameters(P,y,u,s)
                assert_allclose(P.intrinsic(y+s*P.b+z[:,None]*u),0.,atol=2e-14)
                self.assertGreater(width.min(),0.)
    def test_importance_weighting(self):
        for case in ('F1','F3','F4','F5'):
            P=Model(case,1 if case=='F1' else 8)
            x,w=sample(P,16384,18,'interface-tie' if case=='F4' else 'interface')
            self.assertTrue(np.all(w>0));self.assertLessEqual(w.max(),2+1e-12)
            self.assertLess(abs(w.mean()-1),.015)
            self.assertLess(abs(np.mean(w*x[:,0])),.008)
            self.assertLess(abs(np.mean(w*x[:,0]**2)-.08),.008)
    def test_density_domination(self):
        P=Model('F3',8,'signed');S=.04*(np.eye(P.d)+np.ones((P.d,P.d)))
        x=states(P.d,1024,29);D=domination_constant(P)
        wide=multivariate_normal.logpdf(x,P.T*P.b,S+P.T*P.C)
        for s in np.linspace(0,P.T,11):
            narrow=multivariate_normal.logpdf(x,s*P.b,S+s*P.C)
            self.assertLessEqual(np.max(narrow-wide),np.log(D)+1e-12)
    def test_uniform_identical(self):
        x=np.linspace(-1,1,50);V=np.column_stack([np.ones(len(x)),x]);L=V*np.array([1.,2.])
        t=np.linspace(0,1,77);w=np.ones(len(x));initial=V@np.array([2.,.3])
        y,dy,m=solve(V,L,w,initial,t,4,8)
        ref,dref,*_=strong(V,L,w,lambda t:np.zeros((len(x),len(t))),t,4,8,np.array([2.,.3]))
        assert_allclose(y,ref,atol=1e-12);assert_allclose(dy,dref,atol=1e-10)
        self.assertEqual(m['factorizations'],1)
    def test_nonuniform_continuity_and_reuse(self):
        x=np.linspace(-1,1,50);V=np.column_stack([np.ones(len(x)),x]);L=V*np.array([1.,2.])
        t=np.sort(np.r_[.25-1e-10,.25,.25+1e-10,np.linspace(0,1,21)]);w=np.ones(len(x))
        y,dy,m=solve(V,L,w,V@np.array([2.,.3]),t,6,36,mesh_kind='dyadic')
        assert_allclose(y,np.array([2*np.exp(-t),.3*np.exp(-2*t)]),atol=1e-9)
        self.assertEqual(m['factorizations'],8)
        self.assertEqual(m['unknowns'],2*6*36)
    def test_sample_positivity(self):
        x=np.linspace(-1,1,40);V=np.column_stack([np.ones(len(x)),x]);L=V*np.array([1.,2.])
        t=np.sort(np.r_[0.,(np.arange(4)[:,None]+[.25,.65,1.]).ravel()/4])
        u,_,m=solve(V,L,np.ones(len(x)),.2+x,t,4,4,pos=V)
        self.assertGreaterEqual((V@u).min(),-1e-10)
        self.assertLess(m['sampled_constraint_violation'],1e-10)
if __name__=='__main__':unittest.main(verbosity=2)
