"""Independent differentiation tests (covariance directions) and identities."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import unittest
import numpy as np
from numpy.testing import assert_allclose
from models import Model,states
from payoff_probe import payoff_bank
from operator_basis import geometry,operator_bank,H,Phi,HD2
from scipy.linalg import eigh
from run_pilot import rms

class Stage4Tests(unittest.TestCase):
    def test_original_payoff_columns_preserved(self):
        for case in ('F1','F2','F3','F4','F5'):
            p=Model(case,1 if case=='F1' else 4,'signed')
            x=states(p.d,32,23)
            v,l,_=operator_bank(p,x,'payoff')
            v0,l0=payoff_bank(p,x)
            assert_allclose(v,v0,rtol=1e-13,atol=1e-14)
            assert_allclose(l,l0,rtol=1e-10,atol=2e-10)
    def test_derivative_of_enrichment_parameter(self):
        for case in ('F1','F2','F3','F4','F5'):
            p=Model(case,1 if case=='F1' else 4,'signed')
            x=states(p.d,32,23)
            g,B,Q=geometry(p,x,.025 if case=='F4' else None)
            e=.04
            d=1e-6
            f0=H(g,e).v
            f1=H(g+d*B,(Q*d+e*e).sqrt()).v
            f2=H(g+2*d*B,(Q*(2*d)+e*e).sqrt()).v
            approx=(-3*f0+4*f1-f2)/(2*d)
            truth=B.v*Phi(g,e).v+.5*Q.v*HD2(g,e).v
            assert_allclose(approx,truth,rtol=1e-5,atol=1e-7)
    def test_all_operator_columns(self):
        for case in ('F1','F2','F3','F4','F5'):
            p=Model(case,1 if case=='F1' else 4,'signed')
            x=states(p.d,32,23)
            V,L,_=operator_bank(p,x,'union')
            # Fourth-order Richardson extrapolation of directional central
            # difference approximations. Tiny steps cause cancellation
            # for nearly affine columns, so h=1e-3 is intentional.
            eig,q=eigh(p.C)
            def fd(h):
                B=operator_bank(p,x+h*p.b,'union')[0]
                M=operator_bank(p,x-h*p.b,'union')[0]
                a=(B-M)/(2*h)
                for i in range(p.d):
                    e=h*q[:,i]*np.sqrt(eig[i])
                    B=operator_bank(p,x+e,'union')[0]
                    M=operator_bank(p,x-e,'union')[0]
                    a+=.5*(B+M-2*V)/h**2
                return a
            h=.001
            a=(4*fd(h/2)-fd(h))/3
            diff=(p.r*V-a)-L
            rel=np.max(np.sqrt(np.mean(diff**2,axis=0))/np.maximum(1e-3,np.sqrt(np.mean(L**2,axis=0))))
            print(case,'maximum column-scaled FD disagreement',rel)
            self.assertLess(rel,2e-5)
    def test_moment_and_switch_differentiation(self):
        from moment_basis import moment_bank
        from switch_basis import switch_bank,factor_bank
        for case,make in [('F3',moment_bank),('F5',moment_bank),
                          ('F4',lambda P,x:switch_bank(P,x,order=32)),
                          ('F4',lambda P,x:factor_bank(P,x,order=16,nfactor=4))]:
            p=Model(case,4,'signed');x=states(4,8,9)
            V,L,_=make(p,x);eig,q=eigh(p.C)
            def fd(h):
                a=(make(p,x+h*p.b)[0]-make(p,x-h*p.b)[0])/(2*h)
                for i in range(p.d):
                    e=h*q[:,i]*np.sqrt(eig[i])
                    a+=.5*(make(p,x+e)[0]+make(p,x-e)[0]-2*V)/h**2
                return a
            a=(4*fd(.0005)-fd(.001))/3
            diff=(p.r*V-a)-L
            rel=np.max(np.sqrt(np.mean(diff**2,axis=0))/np.maximum(1e-3,np.sqrt(np.mean(L**2,axis=0))))
            print('moment/switch',case,rel)
            self.assertLess(rel,1e-4)
    def test_conditional_rqmc(self):
        from reference_refinement import conditional_rqmc
        from references import rqmc
        for case in ('F3','F5'):
            p=Model(case,4,'signed');x=states(4,8,51)
            y,u=conditional_rqmc(p,x,.5,4096,8)
            v,w,_=rqmc(p,x,.5,8192,8,60000)
            self.assertLess(np.max(abs(y-v)),3e-4)
            self.assertTrue(np.all(np.isfinite(u)))
    def test_chunk_invariance(self):
        p=Model('F4',4);x=states(4,32,1)
        v,l,k=operator_bank(p,x,'union',chunk=7)
        w,m,j=operator_bank(p,x,'union',chunk=32)
        self.assertEqual(k,j)
        assert_allclose(v,w,atol=1e-12)
        assert_allclose(l,m,atol=1e-9)
if __name__=='__main__':unittest.main(verbosity=2)
