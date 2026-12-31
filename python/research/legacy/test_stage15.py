"""Manufactured and structural tests for the consolidation code."""
import unittest
import numpy as np
from numpy.testing import assert_allclose
from models import Model,states
from run_stage15 import basis15, raw_labels, free_trajectory, CONFIG
from graph13 import basis
from run_stage13 import make_lift
from verify_results11 import raw
from recover13 import Recovery13
from audit_trajectory10 import eval_trajectory
from paper1_core import time_basis
from run_stage11 import aset

class Stage15Tests(unittest.TestCase):
    def test_scalar_forcing_and_continuity(self):
        v=np.ones((12,1));lam=.05;mesh=np.linspace(0,1,5)
        s=Recovery13(v,lam*v,mesh,np.zeros(12))
        f=s.prepare(lambda t:np.ones((12,len(t))))
        a,c=free_trajectory(s,f);t=np.linspace(0,1,51)
        z,dz=eval_trajectory(mesh,a,c,t)
        assert_allclose(z[0],-np.expm1(-lam*t)/lam,atol=1e-10)
        assert_allclose(dz[0]+lam*z[0],1.,atol=1e-8)
        assert_allclose(a[0],0.)
        assert_allclose(a[1:],a[:-1]+c[:-1]@s.end,atol=1e-13)
    def test_free_update_equals_original(self):
        V=np.tile(np.eye(2),(6,1));L=V@np.array([[.2,.1],[-.01,.5]])
        mesh=np.linspace(0,1,4);s=Recovery13(V,L,mesh,np.zeros(len(V)))
        f=s.prepare(lambda t:np.sin(t)[None,:]*np.arange(1,len(V)+1)[:,None])
        a,c=free_trajectory(s,f)
        b,d,_=s.solve(f,np.ones((1,2)),np.zeros((3,1,4)),np.zeros((3,1,4)),np.ones(2))
        assert_allclose(a,b);assert_allclose(c,d)
    @classmethod
    def setUpClass(cls):
        cls.P=Model('F5',8);cls.x=states(8,256,239);cls.xs=states(8,128,819)
        cls.ix=aset(cls.P)
        cls.V,cls.L=raw(cls.P,cls.x,cls.ix);cls.Vs,cls.Ls=raw(cls.P,cls.xs,cls.ix)
        cls.labels=raw_labels(cls.P,cls.x)
    def get(self,m):
        return basis15(self.P,self.x,self.V,self.L,self.xs,self.Vs,self.Ls,len(self.ix),self.labels,CONFIG[m])
    def test_full_span_matches_inherited(self):
        C,_=self.get('fixed_full');D,_,_,_,_=basis(self.P,self.x,self.V,self.L,self.xs,self.Vs,self.Ls,lambda z:make_lift(self.P,z,True),len(self.ix))
        B=np.vstack((self.V,.03*self.L));q,_=np.linalg.qr(B@D)
        self.assertLess(np.linalg.norm(q@(q.T@(B@C))-B@C)/np.linalg.norm(B@C), 1e-5)
        self.assertEqual(C.shape,D.shape)
    def test_exact_fifth_order_removal(self):
        C,n=self.get('fixed_no5')
        ids=[j for j,l in enumerate(self.labels) if l.startswith('cumulant5(')]
        self.assertGreater(len(ids),0);self.assertEqual(n['fifth_columns_omitted'],len(ids))
        assert_allclose(C[ids],0.,atol=0)
    def test_lean_rank_and_anchor_removal(self):
        C,n=self.get('fixed_lean');self.assertEqual(n['payoff_actions'],8);self.assertEqual(n['source_actions'],7)
        self.assertLessEqual(C.shape[1],16);assert_allclose(C[-2*len(self.ix):],0.,atol=0)
    def test_source_and_payoff_are_separate(self):
        C,n=self.get('fixed_source');D,m=self.get('fixed_payoff')
        self.assertEqual(n['payoff_actions'],0);self.assertEqual(m['source_actions'],0)
        self.assertLessEqual(C.shape[1],15+2*len(self.ix));self.assertLessEqual(D.shape[1],25+2*len(self.ix))
if __name__=='__main__':unittest.main()
