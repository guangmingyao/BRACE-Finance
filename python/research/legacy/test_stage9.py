"""Analytic and manufactured tests for stage 9. No regression reference fit."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import unittest
import numpy as np
from numpy.testing import assert_allclose
from models import Model,states
from bounds9 import bounds,metrics
from stable9 import solve9,whitened_projection,augment_constant
from recovery8 import solve_forced,mesh8
from maxlift9 import MaxLift,CachedSource
from perturb9 import PerturbMaxLift,elementary
from references import maximum_quadrature,geometric_call
from max8 import maximum_local_quadrature
from stress9 import stress_states
from adaptive8 import FIXED,allocate,draw,mixture_weight

class Stage9Tests(unittest.TestCase):
    def test_bounds_maturity_and_direct(self):
        for case in ('F1','F2','F3','F4','F5'):
            p=Model(case,1 if case=='F1' else 8);x=states(p.d,32,42)
            lo,hi=bounds(p,x,[0.,.1,1.])
            assert_allclose(lo[:,0],p.payoff(x),atol=1e-14)
            self.assertTrue((hi>=lo-1e-14).all());self.assertTrue((lo>=-1e-14).all())
            if case in ('F1','F2','F4'):
                for j,t in enumerate([0.,.1,1.]):
                    ref=maximum_local_quadrature(p,x,t,32,96) if case=='F4' else geometric_call(p,x,t)
                    self.assertTrue(np.all(ref>=lo[:,j]-1e-9) and np.all(ref<=hi[:,j]+1e-9))
    def test_unconstrained_identity(self):
        x=np.linspace(-1,1,80);V=np.column_stack((1+0*x,x,x*x));L=.1*V;w=np.ones(len(x));h=V@[1.,2.,.8];t=np.r_[0.,.001,.01,.5,1.]
        a,da,_=solve_forced(V,L,w,h,t,mesh=mesh8('dyadic'));b,db,_=solve9(V,L,w,h,t)
        assert_allclose(a,b,atol=1e-12);assert_allclose(da,db,atol=1e-10)
    def test_whitened_projection(self):
        H=np.array([[1.,0.],[0.,1.],[1.,1.]])
        d,it,v,ok=whitened_projection(H,np.array([1.,2.,2.9]),max_outer=8,tol=1e-8)
        assert_allclose(d,[1.,2.],atol=1e-7);self.assertTrue(ok);self.assertLess(v,1e-8)
    def test_constrained_manufactured(self):
        # Exact unconstrained solution c=-t violates positivity. Recovery
        # must enforce all guard nodes without clipping output.
        x=np.linspace(-1,1,64);V=np.column_stack((1+0*x,x));L=np.zeros_like(V)
        w=np.ones(len(x));mesh=np.linspace(0,1,9);tt=(mesh[:-1,None]+np.diff(mesh)[:,None]*np.array([.25,.5,.75,1.])).ravel()
        def rhs(t):return -np.ones((len(x),len(t)))
        def B(t):return np.zeros((len(x),len(t))),np.ones((len(x),len(t)))
        z,dz,m=solve9(V,L,w,np.zeros(len(x)),tt,mesh=mesh,Ffun=rhs,guard=V,boundsfun=B,repair=np.array([1.,0.]),mode='lower',tol=1e-9)
        self.assertTrue(np.all(V@z>=-1e-9));self.assertEqual(m['failed_slabs'],0);self.assertLess(m['guard_max_violation'],1e-9)
    def test_ridge_forced_identity(self):
        # Scalar analytic solution when ridge=0; ridge penalizes value,
        # not generator shift, and cannot increase optimized objective.
        V=np.ones((20,1));L=V*.4;w=np.ones(20);t=np.linspace(0,1,101);f=lambda t:np.ones((20,len(t)))
        a,_,_=solve9(V,L,w,np.zeros(20),t,Ffun=f)
        b,_,_=solve9(V,L,w,np.zeros(20),t,Ffun=f,ridge=.1)
        assert_allclose(a[0],(1-np.exp(-.4*t))/.4,atol=1e-10)
        self.assertLess(b[0,-1],a[0,-1])
    def test_constant_direction(self):
        x=np.linspace(-1,1,64);V=np.column_stack((x,x*x,np.ones_like(x)));L=.03*V
        C,q=augment_constant(V,L,np.ones(len(x)),np.eye(2),.03)
        assert_allclose(V@C@q,1,atol=1e-10)
    def test_proxy_maturity_and_independent_price(self):
        p=Model('F4',4);x=states(4,16,77);lift=MaxLift(p,x,64);ind=Model('F4',4,'independent')
        a,r=lift.fields([0.,.001,.1,.25]);assert_allclose(a[:,0],p.payoff(x),atol=0)
        for k,t in enumerate([.001,.1,.25],1):
            assert_allclose(a[:,k],maximum_local_quadrature(ind,x,t,8,96),rtol=2e-8,atol=1e-10)
            self.assertTrue(np.all(r[:,k]>=-1e-14))
        with self.assertRaises(ValueError):MaxLift(ind,x)
    def test_proxy_original_generator_residual(self):
        p=Model('F4',4);x=stress_states(p,8,44);t=.06;lift=MaxLift(p,x,64)
        a,R=lift.fields([t]);eps=1e-4;e=np.eye(p.d)*eps;D=np.zeros(len(x))
        def v(y):return MaxLift(p,y,64).fields([t])[0][:,0]
        for i in range(p.d):
            for j in range(i):
                cross=(v(x+e[i]+e[j])-v(x+e[i]-e[j])-v(x-e[i]+e[j])+v(x-e[i]-e[j]))/(4*eps**2)
                D+=p.C[i,j]*cross
        assert_allclose(R[:,0],-D,rtol=3e-6,atol=2e-7)
    def test_perturbation_residual(self):
        p=Model('F4',4);x=stress_states(p,8,44);t=.06;L=PerturbMaxLift(p,x,64)
        a,R=L.fields([0.,t]);base,R0=MaxLift(p,x,64).fields([t])
        assert_allclose(a[:,0],p.payoff(x),atol=0);assert_allclose(a[:,1],base[:,0]-t*R0[:,0],atol=2e-13)
        eps=1e-4;e=np.eye(p.d)*eps;D=np.zeros(len(x))
        def v(y):return MaxLift(p,y,64).fields([t])[1][:,0]
        for i in range(p.d):
            for j in range(i):
                D+=p.C[i,j]*(v(x+e[i]+e[j])-v(x+e[i]-e[j])-v(x-e[i]+e[j])+v(x-e[i]-e[j]))/(4*eps**2)
        assert_allclose(R[:,1],t*D,rtol=2e-5,atol=2e-7)
    def test_proxy_greeks_fd(self):
        p=Model('F4',4);x=states(4,8,43);t=[.01,.25];i=0;eps=5e-5;e=np.zeros(p.d);e[i]=eps
        f=MaxLift(p,x,64);a=MaxLift(p,x+e,64).values(t);b=f.values(t);m=MaxLift(p,x-e,64).values(t)
        S=np.exp(x[:,i,None]);d=(a-m)/(2*eps);dd=(a+m-2*b)/eps**2
        assert_allclose(f.greeks(t,i)[:,:,0],d/S,atol=2e-7,rtol=1e-6);assert_allclose(f.greeks(t,i)[:,:,1],(dd-d)/S**2,atol=3e-6,rtol=2e-5)
    def test_shrunk_proposal(self):
        a=np.array([.25,0,0,0,.75,0,0,0]);b=allocate(.5*a+.5*FIXED)/32.
        self.assertTrue((b>0).all());self.assertGreaterEqual(b[0],.25);assert_allclose(b.sum(),1)
        p=Model('F5',50);x,w,c=draw(p,1024,44,b)
        assert_allclose(w,mixture_weight(p,x,c));self.assertLessEqual(w.max(),4+1e-12)
    def test_stress_winner_and_strike(self):
        p=Model('F4',8);x=stress_states(p,32,88);s=np.sort(x,axis=1)
        self.assertLess(np.max(s[:,-1]-s[:,-2]),.0031);self.assertLess(np.max(abs(s[:16,-1]-np.log(p.strike))),.0031)
        p=Model('F5',8);x=stress_states(p,32,88);self.assertLess(np.max(abs(p.intrinsic(x))),.03)

if __name__=='__main__':unittest.main()
