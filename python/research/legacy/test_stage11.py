"""Tests of Stage 11 adaptive constraints and residual-budgeted combination."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import unittest
import numpy as np
from numpy.testing import assert_allclose
from scipy import linalg as la
from recover11 import (max_step,diverse,line_min,price_repair,group_scale,weights,score,
                       local_recovery,solve11,flat)
from recover10 import solve10,time_cache
from recovery5 import factor
from paper1_core import time_basis
from mix11 import select11,normalized_gaps,coverage_gaps,shape_objective,residual_gram,shape_gaps
from models import Model,states
from shape10 import delta_cap
from greeks7 import geometric_greeks
from audit_trajectory10 import eval_trajectory

class Data:
    # state-major, 2 assets per group, two states. Price constraints z0>=0.
    A=np.array([[1.,0.],[1.,.1],[0.,1.],[0.,1.],[0.,1.],[0.,1.],
                [0.,-1.],[0.,-1.],[0.,-1.],[0.,-1.],
                [0.,1.],[0.,1.],[0.,1.],[0.,1.]])
    Aprice=A[:2];groups=np.repeat(np.arange(4),[2,4,4,4])
    def rhs(self,t):
        t=np.asarray(t);return np.vstack((np.zeros((2,len(t))),np.ones((4,len(t)))*.08*t,
                          -np.ones((4,len(t)))*.25,np.zeros((4,len(t)))))
class Stage11Tests(unittest.TestCase):
    def test_diverse(self):
        g=np.r_[np.zeros(2,int),np.repeat(np.arange(1,4),12)]
        rng=np.random.default_rng(11);a=rng.random((len(g),16))
        rr,tt=diverse(a,g,2,per_group=6,bins=4)
        for k in (1,2,3):
            r=rr[g[rr]==k];t=tt[g[rr]==k];ids=np.flatnonzero(g==k)
            ss=(r-ids[0])//2
            self.assertEqual(len(ss),6);self.assertEqual(len(np.unique(ss)),6);self.assertGreaterEqual(len(np.unique(t//4)),4)
    def test_max_step_exact(self):
        v=np.array([.3,.2]);h=np.array([1.,-.2]);r=.6
        a=max_step(v,h,r)
        self.assertGreater(a,0);self.assertLess(a,1);assert_allclose(la.norm(v+a*h),r,atol=1e-13)
        self.assertEqual(max_step(v,np.zeros(2),r),1.)
        self.assertEqual(max_step(np.array([1.]),np.array([1.]),1.),0.)
    def test_line_min(self):
        g0=np.array([[1.,-1.],[0.,.5]]);g1=np.array([[-1.,1.],[0.,.5]])
        w=np.ones((2,1));a=line_min(g0,g1,w);assert_allclose(a,.5,atol=3e-7)
        self.assertLess(score(g0+a*(g1-g0),w),score(g0,w))
    def test_price_repair(self):
        a=np.array([.01,0.]);A=np.array([[1.,1.],[1.,-1.]])
        T,_=time_basis(np.array([.25,.5,1.]),2);c=np.array([[-1.,.1],[.3,-.1]])
        v,h=price_repair(c,a,A,np.zeros((2,3)),T,np.array([1.,0.]))
        self.assertGreater(h,0);assert_allclose(v[1],c[1]);self.assertGreaterEqual((A@(a[:,None]+v@T.T)).min(),-1e-12)
    def test_local_cap_and_score(self):
        rng=np.random.default_rng(3);mat=rng.normal(size=(24,4));rhs=rng.normal(size=24)*.04;X,U,_=factor(mat)
        T,_=time_basis(np.linspace(.25,1,4),2);d=Data();b=d.rhs(np.linspace(.25,1,4))
        c,cp,q=local_recovery(mat,rhs,X,U,np.zeros(2),d.Aprice,b[:2],d.A,b,T,np.array([1.,0.]),d.groups,2,.25,rounds=4,directions=('elastic','full','diverse'))
        rp=la.norm(mat@flat(cp)-rhs);r=la.norm(mat@flat(c)-rhs)
        assert_allclose(rp,q['local_price_residual']);assert_allclose(r,q['local_residual'])
        self.assertLessEqual(r,1.25*rp+1e-12);self.assertLessEqual(q['shape_final_score'],q['shape_initial_score']+1e-12)
        self.assertLessEqual(np.max(b[:2]-d.Aprice@(c@T.T)),1e-9)
    def test_price_zero_matches_stage10_trace(self):
        x=np.linspace(-1,1,32);V=np.column_stack((np.ones_like(x),x));L=.1*V
        t=np.array([0.,.1,.25,.5,1.]);mesh=np.array([0.,.25,.5,1.]);d=Data()
        F=lambda t: np.broadcast_to(-.1+0.08*x[:,None],(len(x),len(t)))
        z,dz,m=solve11(V,L,np.ones(len(x)),np.zeros(len(x)),t,d,np.array([1.,0.]),budget=0.,nassets=2,mesh=mesh,Ffun=F)
        p,dp,mp=solve10(V,L,np.ones(len(x)),np.zeros(len(x)),t,d,np.array([1.,0.]),mode='price_dense',mesh=mesh,Ffun=F)
        assert_allclose(z,p,atol=1e-12);assert_allclose(dz,dp,atol=1e-10)
        tr=m['trajectory'];zz,dd=eval_trajectory(mesh,tr['trace'],tr['coefficients'],t);assert_allclose(zz,z,atol=1e-12)
    def test_global_exact_quadratic_caps(self):
        a=np.array([[1.,0.],[1.8,0.],[.7,.1]])
        b=np.array([[1.,0.],[1.2,0.],[1.7,0.]])
        grams=np.array([a@a.T,b@b.T]);G=np.array([[1.,-1.,-.8],[.5,-.8,-.2]])
        w,info=select11(grams,G,.1)
        assert_allclose(w.sum(),1.);self.assertTrue(np.all(w>=0))
        self.assertLessEqual(info['mu_ratio'],1.1+1e-8);self.assertLessEqual(info['transport_ratio'],1.1+1e-8)
        self.assertLess(info['screen_final'],info['screen_initial']);self.assertGreater(w[1]+w[2],0)
        assert_allclose(residual_gram(a),a@a.T)
    def test_coverage_normalization_and_derivative(self):
        rng=np.random.default_rng(42);g=rng.normal(size=(4,3,10))*.01;G,s=normalized_gaps(g);H,n,W=coverage_gaps(g,s)
        self.assertEqual(G.shape,H.shape);self.assertTrue(np.all(W>0));w=np.ones(4)/4
        v,d=shape_objective(H,w);e=np.eye(4)[1]*1e-6
        assert_allclose(d[1],(shape_objective(H,w+e)[0]-shape_objective(H,w-e)[0])/(2e-6),rtol=1e-6)
    def test_f2_transformed_not_diagonal_gamma(self):
        p=Model('F2',8);x=np.ones((2,8));t=np.array([.05,.2]);assets=[0,7]
        a=np.stack([np.stack([geometric_greeks(p,x,s,i) for s in t],axis=1) for i in assets],axis=1)
        self.assertTrue((a[:,:,:,1]<0).any())
        g=shape_gaps(p,x,t,assets,a[:,:,:,0],a[:,:,:,1])
        self.assertLessEqual(g.max(),1e-12)

if __name__=='__main__':unittest.main()
