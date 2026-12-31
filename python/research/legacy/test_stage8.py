"""Checks of mathematics, preserved recovery and sampling without references."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import unittest
import numpy as np
from numpy.testing import assert_allclose
from scipy.special import ndtr
from models import Model,states
from operator_basis import geometry,H
from lift8 import LocalLift
from adaptive8 import FIXED,draw,adapt,logratios,mixture_weight,allocate
from recovery8 import mesh8,quadrature_grid,solve_forced
from recovery5 import solve
from layer8 import short_features,force_actions
from grouped7 import grouped_bank

class Stage8Tests(unittest.TestCase):
    def test_mixture_exact_ratios_and_allocation(self):
        p=Model('F5',8);x,w,a=draw(p,1024,9021)
        self.assertEqual(len(x),1024);self.assertTrue(np.all(w>0));self.assertLessEqual(w.max(),4+1e-12)
        assert_allclose(w,1/(np.exp(logratios(p,x))@a),rtol=1e-12)
        assert_allclose(a,FIXED);self.assertEqual(allocate(a).sum(),32)
        self.assertFalse(np.array_equal(x,draw(p,1024,8021)[0]))
        base=np.zeros(8);base[0]=1;assert_allclose(mixture_weight(p,x,base),1)
    def test_weighted_gaussian_moments(self):
        p=Model('F5',8);x,w,a=draw(p,16384,9921)
        assert_allclose(w.mean(),1,atol=.018)
        assert_allclose((w[:,None]*x).mean(0),0,atol=.012)
        assert_allclose((x*w[:,None]).T@x/len(x),.04*(np.eye(8)+1),atol=.006)
    def test_adaptation_convex_pilot(self):
        p=Model('F5',8);x,w,_=draw(p,1024,1119)
        F=np.exp(-p.intrinsic(x)**2/.0002)
        a,diag=adapt(p,x,w,F)
        self.assertTrue(diag['success'])
        self.assertLessEqual(diag['continuous_second_moment'],diag['fixed_second_moment']*(1+1e-8))
        self.assertGreaterEqual(a[0],.25);assert_allclose(a.sum(),1)
        self.assertTrue(np.isfinite(mixture_weight(p,x,a)).all())
    def test_lift_maturity_and_residual(self):
        for case in ('F1','F2','F3','F5'):
            p=Model(case,1 if case=='F1' else 8);x=states(p.d,64,53);lift=LocalLift(p,x)
            assert_allclose(lift.fields([0])[0][:,0],p.payoff(x),atol=0)
            g,B,Q=geometry(p,x)
            for t in (.0001,.001,.25,1.):
                m=g+t*B;s=(t*Q).sqrt();z=m.v/s.v;pdf=np.exp(-.5*z*z)/np.sqrt(2*np.pi)
                j=H(m,s);res=np.exp(-p.r*t)*(ndtr(z)*B.v+pdf*Q.v/(2*s.v)-j.a)
                val,rx=lift.fields([t]);assert_allclose(val[:,0],np.exp(-p.r*t)*j.v,atol=1e-14)
                assert_allclose(rx[:,0],res,atol=1e-11,rtol=1e-9)
        with self.assertRaises(ValueError):LocalLift(Model('F4',8),states(8,8,22))
    def test_analytic_lift_greeks(self):
        for c in ('F1','F2','F3','F5'):
            p=Model(c,1 if c=='F1' else 8);x=states(p.d,32,75);i=p.d-1
            S=np.exp(x[:,i,None]);eps=8e-5;e=np.zeros(p.d);e[i]=eps;t=np.array([.001,.25,1.])
            a=LocalLift(p,x+e).fields(t)[0];b=LocalLift(p,x).fields(t)[0];m=LocalLift(p,x-e).fields(t)[0]
            ap=LocalLift(p,x+2*e).fields(t)[0];mm=LocalLift(p,x-2*e).fields(t)[0]
            dx=(-ap+8*a-8*m+mm)/(12*eps);dxx=(-ap+16*a-30*b+16*m-mm)/(12*eps**2)
            q=LocalLift(p,x).greeks(t,i)
            assert_allclose(q[:,:,0],dx/S,atol=1e-7);assert_allclose(q[:,:,1],(dxx-dx)/S**2,atol=2e-6,rtol=1e-5)
    def test_mesh_and_uniform_identity(self):
        x=np.linspace(-1,1,80);V=np.column_stack((1+x*0,x,x*x));L=.1*V;w=np.ones(len(x));h=V@[1.,2.,.8]
        q,wt=quadrature_grid(mesh8('dyadic'));self.assertTrue((q>0).all());assert_allclose(wt.sum(),1)
        assert_allclose(wt@q**4,.2,atol=1e-14)
        t=np.unique(np.r_[mesh8('uniform'),.0001,.001,.01,.1])
        a,da,_=solve(V,L,w,h,t,6,64);b,db,_=solve_forced(V,L,w,h,t)
        assert_allclose(a,b,atol=1e-12);assert_allclose(da,db,atol=1e-11)
    def test_forced_polynomial_exact_and_continuity(self):
        x=np.linspace(-1,1,64);v=np.column_stack((1+0*x,x));L=v@np.diag([.2,.7]);w=np.ones(len(x))
        def coeff(t):return np.stack((t+t*t,2*t**3),axis=0)
        def deriv(t):return np.stack((1+2*t,6*t*t),axis=0)
        def source(t):return v@deriv(t)+L@coeff(t)
        mesh=mesh8('dyadic');t=np.unique(np.r_[mesh,np.maximum(0,mesh-1e-11),np.minimum(1,mesh+1e-11)])
        a,b,_=solve_forced(v,L,w,np.zeros(len(x)),t,6,mesh,source)
        assert_allclose(a,coeff(t),atol=2e-11);assert_allclose(b,deriv(t),atol=2e-9)
    def test_local_max_quadrature(self):
        from max8 import maximum_local_quadrature
        from references import maximum_quadrature
        p=Model('F4',8);x=states(8,16,42)
        assert_allclose(maximum_local_quadrature(p,x,0),p.payoff(x))
        for t in (.001,.05,.25):
            assert_allclose(maximum_local_quadrature(p,x,t,32,96),maximum_quadrature(p,x,t,64,256),atol=1e-9,rtol=1e-7)
    def test_source_inverse_features_finite(self):
        p=Model('F5',8);x=states(8,128,42);xs=states(8,64,142)
        a,b,_=grouped_bank(p,x);c,d,_=short_features(p,x);u,w,_=grouped_bank(p,xs);g,h,_=short_features(p,xs)
        V=np.column_stack((a,c));L=np.column_stack((b,d));Vs=np.column_stack((u,g));Ls=np.column_stack((w,h))
        C,diag=force_actions(V,L,np.ones(len(x)),p,x,Vs,Ls,xs,times=(.001,.1),powers=2)
        self.assertEqual(C.shape,(V.shape[1],4));self.assertEqual(len(diag),4);self.assertTrue(np.isfinite(C).all())
        self.assertTrue(np.isfinite([q['train_defect'] for q in diag]).all())
if __name__=='__main__':unittest.main()
