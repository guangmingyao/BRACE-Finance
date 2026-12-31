"""Local tests of graph selection/restriction and residual-limited recovery."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import unittest
import numpy as np
from numpy.testing import assert_allclose
from graph13 import graph,screen,doptimal,diagnostic
from recover13 import cap_fraction,Recovery13
from recover12 import BASE,AUDIT
from audit_trajectory10 import eval_trajectory
from models import Model,states
from stress9 import stress_states
from sampling5 import sample

class TestStage13(unittest.TestCase):
    def test_graph_norm(self):
        V=np.array([[1.,2.],[3.,4.]])
        L=V*2.;w=np.array([1.,3.]);z=np.array([.2,.3])
        assert_allclose(np.linalg.norm(graph(V,L,w)@z)**2,
                        np.sum(w*((V@z)**2+(.03*L@z)**2))/w.sum())
    def test_doptimal_unique_reproducible(self):
        rng=np.random.default_rng(45);V=rng.normal(size=(24,5));L=rng.normal(size=(24,5));p=[(rng.normal(size=(20,5)),rng.normal(size=(20,5))) for _ in range(2)]
        a,logs=doptimal(V,L,p,8);b,_=doptimal(V,L,p,8)
        for x,y in zip(a,b):
            assert_allclose(x,y);self.assertEqual(len(set(x)),8)
        for pool in range(2):
            v=np.array([r['logdet_gain'] for r in logs if r['pool']==pool])
            self.assertTrue(np.all(np.diff(v)<=1e-10))
    def test_screen_rejects_unseen_operator_mode(self):
        V=np.eye(4);L=np.zeros_like(V);Vc=V.copy();Lc=np.zeros_like(V);Lc[:,3]=1e6
        W,log=screen(V,L,[(Vc,Lc)])
        self.assertEqual(W.shape[1],3);self.assertLess(log['max_ratios'][0],4.0000001)
        assert_allclose((graph(V,L)@W).T@(graph(V,L)@W),np.eye(3),atol=1e-11)
    def test_constant_protection_multi_law(self):
        rng=np.random.default_rng(9);V=np.column_stack([rng.normal(size=(100,5)),np.ones(100)]);L=np.column_stack([rng.normal(size=(100,5)),np.full(100,.03)])
        Vc=V.copy();Lc=L.copy();Vc[:,3]*=100.;Lc[:,3]*=100.
        Vd=V.copy();Ld=L.copy();Ld[:,1]*=1e4
        W,log=screen(V,L,[(Vc,Lc),(Vd,Ld)],constant=np.eye(6)[:,-1])
        self.assertLessEqual(max(log['max_ratios']),np.sqrt(17)+1e-7)
        assert_allclose(V@W[:,-1]*np.linalg.norm(graph(V,L)[:,-1]),1,atol=1e-12)
        self.assertLess(W.shape[1],6)
    def test_diagnostic_known_transfer(self):
        V=np.eye(3);L=V*0
        d=diagnostic(V,L,np.eye(3),[('same',V,L),('twice',2*V,L)])
        assert_allclose([r['spectral_ratio'] for r in d],[1,2],atol=1e-12)
        assert_allclose(d[0]['mean_leverage'],3)
    def test_quadratic_budget(self):
        a=np.ones((4,3));b=np.vstack((np.ones((2,3)),np.full((2,3),10.)))
        alpha,stats=cap_fraction(a,b,np.array([0,0,1,1]),np.ones(3)/3,1.1)
        assert_allclose(alpha,.01,atol=1e-12)
        for _,r,z in stats:self.assertLessEqual(z,1.1*r+1e-12)
    def test_zero_residual(self):
        a=np.zeros((2,3));b=np.ones_like(a);alpha,_=cap_fraction(a,b,np.array([0,1]),np.ones(3)/3)
        assert_allclose(alpha,0)
    def test_decreasing_norm_can_accept_full(self):
        a=np.ones((3,2));alpha,_=cap_fraction(a,-a,np.zeros(3,int),np.ones(2)/2)
        self.assertEqual(alpha,1.)
    def test_continuous_manufactured_recovery(self):
        V=np.ones((8,1));L=np.zeros_like(V);mesh=np.array([0.,.25,.5,1.])
        groups=np.repeat([0,1],4);R=Recovery13(V,L,mesh,groups)
        full,F=R.prepare_full(lambda t:np.ones((len(V),len(t))))
        guard=np.ones((3,1));b=np.full((len(mesh)-1,len(guard),len(BASE)),-5.)
        ba=np.full((len(mesh)-1,len(guard),len(AUDIT)),-5.)
        tr,cs,logs=R.solve_budget(full,F,guard,b,ba,np.ones(1))
        t=np.linspace(0,1,53);z,dz=eval_trajectory(mesh,tr,cs,t)
        assert_allclose(z[0],t,atol=1e-11);assert_allclose(dz[0],1,atol=1e-10)
    def test_actual_slab_map_scalar(self):
        from propagation13 import slab_map
        V=np.ones((8,1));L=.1*V;mesh=np.array([0.,.25,.5,1.])
        solver=Recovery13(V,L,mesh,np.repeat([0,1],4))
        assert_allclose(slab_map(solver,.25),[[np.exp(-.025)]],rtol=1e-10)
    def test_exact_constant_complement_rank(self):
        from scipy.linalg import null_space
        rng=np.random.default_rng(149)
        V=np.column_stack([rng.normal(size=(64,6)),np.ones(64)])
        L=np.column_stack([rng.normal(size=(64,6)),np.full(64,.03)])
        A=graph(V,L);base=np.eye(7);e=base[:,-1]
        z=null_space(((A@e)@(A@base))[None,:])
        self.assertEqual(z.shape,(7,6))
        C,_=screen(V,L,[(V,L)],base@z,e)
        self.assertLessEqual(C.shape[1],base.shape[1])
    def test_proposals_respect_model(self):
        for p in (Model('F4',8),Model('F5',50),Model('F5',100)):
            x=stress_states(p,128,334);self.assertTrue(np.all(np.isfinite(x)))
            self.assertEqual(x.shape,(128,p.d));self.assertTrue(np.all(np.isfinite(p.payoff(x))))
            v,w=sample(p,128,335,'interface-tie' if p.case=='F4' else 'interface')
            self.assertTrue(np.all(w>0));self.assertEqual(v.shape,x.shape)
if __name__=='__main__':unittest.main()
