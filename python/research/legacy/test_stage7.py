"""Independent tests for grouped factor cumulants, compact switching,
conditional Greeks, and the space-time residual score."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import unittest
import numpy as np
from numpy.testing import assert_allclose
from models import Model,states
from grouped7 import grouped_jets,grouped_bank,grouping,partitions
from cumulant6 import cumulant_jet,cumulant_bank
from run_stage5 import bank as old_bank
from switch6 import switch_enrichment
from switch7 import fast_switch
from greeks7 import max_factor_greeks,conditional_greeks,geometric_greeks
from references import maximum_quadrature,geometric_call
from reference_refinement import conditional_rqmc
from recovery5 import solve
from run_stage7 import score_grid,score
from collective7 import direction,conditional_collective
from switch7 import dual_max_bank

class Stage7Tests(unittest.TestCase):
 def test_grouped_exact_cumulants(self):
    for case in ('F3','F5'):
     for corr in ('independent','equicorrelation','signed','ar1'):
      p=Model(case,8,corr);x=states(8,8,42)
      for s in (.001,.25,1.):
       g=grouped_jets(p,x,s)
       for k in (2,3,4,5):
        d=cumulant_jet(p,x,s,k)
        for attr in ('v','g','a'):
         assert_allclose(getattr(g[k],attr),getattr(d,attr),rtol=2e-8,atol=2e-16)
 def test_bank_exact_regression(self):
    for case in ('F3','F5'):
     p=Model(case,8);x=states(8,16,42)
     A,B,k=old_bank(p,x);C,D,q=cumulant_bank(p,x);v,l,j=grouped_bank(p,x)
     self.assertEqual(k+q,j)
     assert_allclose(v,np.column_stack((A,C)),atol=1e-13)
     assert_allclose(l,np.column_stack((B,D)),atol=1e-12)
 def test_high_dim_and_ar1_guard(self):
    for corr in ('equicorrelation','signed','independent'):
     p=Model('F5',100,corr);x=states(100,8,43)
     self.assertLessEqual(len(grouping(p)[2]),8)
     a=grouped_jets(p,x,.25)
     self.assertTrue(all(np.isfinite(j.v).all() and np.isfinite(j.a).all() for j in a.values()))
    with self.assertRaises(ValueError):grouped_jets(Model('F5',32,'ar1'),states(32,8,43),.25)
 def test_fast_switch_exact_same_order(self):
    p=Model('F4',8);x=states(8,16,19)
    A,B,_=switch_enrichment(p,x);v,l,_=fast_switch(p,x,48,10)
    assert_allclose(A,v,atol=1e-13);assert_allclose(B,l,atol=1e-12)
 def test_max_greek_independent_fd(self):
    p=Model('F4',4);x=states(4,8,19);t=.25;e=np.zeros(4);h=2e-4;e[0]=h
    g=max_factor_greeks(p,x,t,0,96,128)
    v=maximum_quadrature(p,x,t,96,256);a=maximum_quadrature(p,x+e,t,96,256);b=maximum_quadrature(p,x-e,t,96,256)
    D=(a-b)/(2*h);G=(a+b-2*v)/h**2
    fd=np.column_stack([D/np.exp(x[:,0]),(G-D)/np.exp(2*x[:,0])])
    assert_allclose(g,fd,atol=3e-6,rtol=3e-5)
 def test_geometric_greeks_fd(self):
    p=Model('F2',4);x=states(4,8,21);t=.25;e=np.zeros(4);h=2e-4;e[0]=h
    g=geometric_greeks(p,x,t,0)
    v=geometric_call(p,x,t);a=geometric_call(p,x+e,t);b=geometric_call(p,x-e,t)
    D=(a-b)/(2*h);G=(a+b-2*v)/h**2
    assert_allclose(g,np.column_stack([D/np.exp(x[:,0]),(G-D)/np.exp(2*x[:,0])]),atol=3e-6,rtol=2e-5)
 def test_signed_greek_sign_and_fd(self):
    p=Model('F5',2);x=states(2,8,21);t=.25
    for i in (0,1):
     g,u=conditional_greeks(p,x,t,i,16384,8)
     self.assertTrue((g[:,0]>=-1e-5).all() if i==0 else (g[:,0]<=1e-5).all())
     self.assertTrue((g[:,1]>=0).all())
     h=2e-4;e=np.zeros(2);e[i]=h
     v=conditional_rqmc(p,x,t,32768,4,seed=952001)[0]
     a=conditional_rqmc(p,x+e,t,32768,4,seed=952001)[0]
     b=conditional_rqmc(p,x-e,t,32768,4,seed=952001)[0]
     D=(a-b)/(2*h);G=(a+b-2*v)/h**2
     fd=np.column_stack([D/np.exp(x[:,i]),(G-D)/np.exp(2*x[:,i])])
     assert_allclose(g,fd,atol=2e-4,rtol=2e-3)
 def test_collective_decomposition_and_price(self):
    for case in ('F3','F5'):
     for corr in ('equicorrelation','independent','signed','ar1'):
      p=Model(case,8,corr);k,F=direction(p);w=p.w if case=='F3' else p.signed_w
      a=k*np.sign(w);assert_allclose(F@F.T+np.outer(a,a),p.C,atol=3e-15)
     p=Model(case,8);x=states(8,16,82);y,u=conditional_collective(p,x,.5,8192,8)
     q,v=conditional_rqmc(p,x,.5,8192,8,seed=927001)
     self.assertLess(np.linalg.norm(y-q),4*np.linalg.norm(u+v)+1e-7)
 def test_collective_greeks_common_path_fd(self):
    for case,i in [('F3',0),('F5',0),('F5',7)]:
     p=Model(case,8);x=states(8,8,33);t=.25;hh=2e-4;e=np.zeros(8);e[i]=hh
     def f(z):return conditional_collective(p,z,t,2048,4)[0]
     h=f(x);a=f(x+e);b=f(x-e)
     D=(a-b)/(2*hh);G=(a+b-2*h)/hh**2
     g,u=conditional_collective(p,x,t,2048,4,asset=i)
     assert_allclose(g,np.column_stack((D/np.exp(x[:,i]),(G-D)/np.exp(2*x[:,i]))),atol=2e-6,rtol=2e-5)
 def test_dual_surrogate_bank(self):
    p=Model('F4',8);x=states(8,8,44);v,l,k=dual_max_bank(p,x,16,4)
    self.assertEqual(v.shape,(8,47));self.assertEqual(v.shape,l.shape);self.assertEqual(len(k),47)
    self.assertTrue(np.isfinite(v).all() and np.isfinite(l).all())
 def test_space_time_selection_score(self):
    x=np.linspace(-1,1,64);V=np.column_stack([np.ones(len(x)),x]);L=V*np.array([.3,2.]);h=V@np.array([1.,.5])
    t,wt=score_grid(8);tt=np.r_[0.,t];Z,DZ,m=solve(V,L,np.ones(len(x)),h,tt,6,8)
    eta,init,R=score(V,L,Z,DZ,h,np.arange(1,len(tt)),wt)
    self.assertLess(eta,1e-7);self.assertLess(init,1e-12);self.assertLess(R,1e-7)
if __name__=='__main__':unittest.main(verbosity=2)
