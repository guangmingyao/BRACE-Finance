import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import unittest
import numpy as np
from scipy.special import ndtr
from models import Model,states,CASES,CORRELATIONS
from references import geometric_call,rqmc,maximum_quadrature
from baseline import bank
from run_pilot import fd_1d

class Stage1Tests(unittest.TestCase):
    def test_covariance_and_payoffs(self):
        for d in (2,8,100):
            for corr in CORRELATIONS:
                for case in CASES[1:]:
                    p=Model(case,d,corr)
                    self.assertTrue(np.linalg.eigvalsh(p.C).min()>0)
                    self.assertEqual(p.payoff(np.zeros((3,d))).shape,(3,))
                    self.assertTrue(np.all(p.payoff(np.zeros((3,d)))>=0))
    def test_one_dimensional_formula(self):
        p=Model('F1',1);x=np.array([[-.2],[0.],[.3]]);t=.5
        d1=(x[:,0]+(p.r-p.div[0]+p.vol[0]**2/2)*t)/(p.vol[0]*np.sqrt(t))
        ref=np.exp(x[:,0]-p.div[0]*t)*ndtr(d1)-np.exp(-p.r*t)*ndtr(d1-p.vol[0]*np.sqrt(t))
        np.testing.assert_allclose(geometric_call(p,x,t),ref,rtol=1e-13)
        np.testing.assert_allclose(geometric_call(p,x,0),p.payoff(x))
    def test_gaussian_reference(self):
        p=Model('F2',8);x=states(8,8,30)
        y,se,_=rqmc(p,x,.5,2**13,8,912)
        err=np.abs(y-geometric_call(p,x,.5))
        self.assertLess(np.max(err),2e-4)
    def test_max_reference(self):
        p=Model('F4',2)
        x=states(2,4,30)
        y=maximum_quadrature(p,x,.5,48,128)
        y2=maximum_quadrature(p,x,.5,96,256)
        np.testing.assert_allclose(y,y2,atol=1e-8)
        mc,se,_=rqmc(p,x,.5,2**14,8,912)
        self.assertLess(np.max(np.abs(mc-y)),2e-4)
    def test_operator(self):
        p=Model('F3',4,'signed');x=states(4,16,30)
        V,L=bank(p,x);h=1e-4;test=p.r*V
        for i in range(p.d):
            e=np.eye(p.d)[i]*h
            vp=bank(p,x+e)[0];vm=bank(p,x-e)[0]
            test-=.5*p.C[i,i]*(vp-2*V+vm)/h**2+p.b[i]*(vp-vm)/(2*h)
            for j in range(i):
                f=np.eye(p.d)[j]*h
                vpp=bank(p,x+e+f)[0];vpm=bank(p,x+e-f)[0]
                vmp=bank(p,x-e+f)[0];vmm=bank(p,x-e-f)[0]
                test-=p.C[i,j]*(vpp-vpm-vmp+vmm)/(4*h*h)
        np.testing.assert_allclose(L,test,rtol=2e-6,atol=2e-5)
    def test_payoff_probe_operator(self):
        from payoff_probe import payoff_bank
        for case in ('F2','F3','F4','F5'):
            p=Model(case,4,'signed');x=states(4,16,30)
            V,L=payoff_bank(p,x);h=2e-5;test=p.r*V
            for i in range(p.d):
                e=np.eye(p.d)[i]*h
                vp=payoff_bank(p,x+e)[0];vm=payoff_bank(p,x-e)[0]
                test-=.5*p.C[i,i]*(vp-2*V+vm)/h**2+p.b[i]*(vp-vm)/(2*h)
                for j in range(i):
                    f=np.eye(p.d)[j]*h
                    vpp=payoff_bank(p,x+e+f)[0];vpm=payoff_bank(p,x+e-f)[0]
                    vmp=payoff_bank(p,x-e+f)[0];vmm=payoff_bank(p,x-e-f)[0]
                    test-=p.C[i,j]*(vpp-vpm-vmp+vmm)/(4*h*h)
            np.testing.assert_allclose(L,test,rtol=3e-4,atol=2e-5)
    def test_fd_1d(self):
        p=Model('F1',1);x=states(1,16,7)
        y=fd_1d(p,x,np.array([.05,.5,1.]))
        ref=np.column_stack([geometric_call(p,x,t) for t in [.05,.5,1.]])
        self.assertLess(np.max(abs(y-ref)),3e-5)
if __name__=='__main__':unittest.main()
