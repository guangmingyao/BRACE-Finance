"""Stage 10 analytic and manufactured tests; independent of price labels."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from types import SimpleNamespace
import unittest
import numpy as np
from numpy.testing import assert_allclose
from models import Model,states
from run_stage7 import bank
from layer8 import short_features
from diag10 import raw_diag,anchors,cumulants
from shape10 import (spot_derivatives,convex_measure,delta_cap,lift_greeks,shape_metrics,
                     ConstraintData,maturity_greeks)
from maxlift9 import MaxLift
from lift8 import LocalLift
from bounds9 import bounds
from greeks7 import geometric_greeks
from recover10 import (bernstein_coeff,bernstein_matrix,hull_lower,split_mid,interp_nodes,
                       time_cache,BASE,DENSE,AUDIT,separate,solve10)
from recovery8 import solve_forced
from paper1_core import time_basis

CFG=SimpleNamespace(switch_pool='dual',switch_order=32,switch_factors=8)
def raw(p,x):
    v,_,_=bank(p,x,CFG);a,_,_=short_features(p,x)
    return np.column_stack((v,a,np.ones(len(x))))

class Stage10Tests(unittest.TestCase):
    def test_raw_values_and_derivatives_all_cases(self):
        for c in ('F1','F2','F3','F4','F5'):
            p=Model(c,1 if c=='F1' else 8);x=states(p.d,8,72);i=p.d-1
            v,d,h=raw_diag(p,x,[i]);r=raw(p,x)
            assert_allclose(v,r,atol=4e-13,rtol=1e-10,err_msg=c)
            e=np.eye(p.d)[i]*1e-5
            a,b,m,q=[raw(p,x+k*e) for k in (2,1,-1,-2)]
            dd=(-a+8*b-8*m+q)/(12*1e-5)
            hh=(-a+16*b-30*r+16*m-q)/(12*1e-10)
            self.assertLess(np.max(abs(d[:,0]-dd))/max(1.,np.max(abs(dd))),2e-6,c)
            self.assertLess(np.max(abs(h[:,0]-hh))/max(1.,np.max(abs(hh))),2e-4,c)
    def test_cumulant_dense_and_grouped_derivatives(self):
        for cor in ('ar1','equicorrelation','signed'):
            p=Model('F5',4,cor);x=states(4,8,89);e=np.eye(4)[3]*2e-4
            a=cumulants(p,x,.07,[3]);b=cumulants(p,x+e,.07,[3]);c=cumulants(p,x-e,.07,[3])
            for j in range(1,6):
                assert_allclose(a[j].d[:,0],(b[j].v-c[j].v)/(.0004),rtol=2e-6,atol=1e-10)
                assert_allclose(a[j].h[:,0],(b[j].v+c[j].v-2*a[j].v)/(4e-8),rtol=2e-5,atol=2e-9)
    def test_sparse_asset_anchors_generator(self):
        for case in ('F3','F5'):
            p=Model(case,8);x=states(8,16,13);i=[0,7];v,L,D,H=anchors(p,x,i)
            assert_allclose(L,p.r*v-p.b[i[0]]*D[:,0]-p.b[i[1]]*D[:,1]-.5*p.C[0,0]*H[:,0]-.5*p.C[7,7]*H[:,1])
            assert_allclose(D[:,0,2:],0);assert_allclose(D[:,1,:2],0)
            d,g=spot_derivatives(x,i,D,H);self.assertTrue(np.all(g>=-1e-15))
            if case=='F5':self.assertTrue(np.all(d[:,1,2:]<=0))
    def test_geometric_correct_convexity_and_cap(self):
        p=Model('F2',8);x=np.vstack((states(8,32,42),np.ones((1,8))));asset=[0,7];t=np.array([.01,.1,1.])
        a=np.stack([np.stack([geometric_greeks(p,x,s,i) for s in t],axis=1) for i in asset],axis=1);d,g=a[:,:,:,0],a[:,:,:,1]
        self.assertTrue(np.any(g<-.001))
        self.assertGreaterEqual(convex_measure(p,x,asset,d,g).min(),-1e-12)
        self.assertTrue(np.all(d<=delta_cap(p,x,t,asset)+1e-12))
        self.assertEqual(shape_metrics(p,x,t,asset,d,g)['convex_fraction'],0)
    def test_exact_maturity_and_max_lift_greeks(self):
        p=Model('F4',4);x=states(4,16,42);l=MaxLift(p,x,64);t=np.array([0.,.001,.04,.25]);ix=[0,2,3]
        d,g=lift_greeks(l,t,ix)
        for j,i in enumerate(ix):
            r=l.greeks(t[1:],i)
            assert_allclose(d[:,j,1:],r[:,:,0],atol=1e-12)
            assert_allclose(g[:,j,1:],r[:,:,1],atol=1e-11)
        a,b=maturity_greeks(p,x,ix);assert_allclose(d[:,:,0],a);assert_allclose(g[:,:,0],b)
    def test_constraint_rhs_matches_physical_margins(self):
        for c in ('F2','F5'):
            p=Model(c,8);x=states(8,16,4);ix=[0,7];t=np.array([0.,.01,.1]);l=LocalLift(p,x)
            v,L,D,H=anchors(p,x,ix);data=ConstraintData(p,x,v,l,x,D,H,l,ix,t)
            z=np.arange(v.shape[1]*len(t)).reshape(v.shape[1],-1)*.001
            m=data.A@z-data.rhs(t)
            lo,_=bounds(p,x,t);assert_allclose(m[:len(x)],v@z+l.fields(t)[0]-lo,atol=1e-12)
            ed,eg=lift_greeks(l,t,ix);d,g=spot_derivatives(x,ix,D@z,H@z);d+=ed;g+=eg
            w=p.signed_w[ix] if c=='F5' else p.w[ix];scale=abs(w)[None,:,None];d0=d*np.sign(w)[None,:,None]
            n=len(x)*len(ix);a=len(x)
            for j,val in enumerate((d0/scale,(delta_cap(p,x,t,ix)-d0)/scale,convex_measure(p,x,ix,d,g)/scale)):
                assert_allclose(m[a+j*n:a+(j+1)*n],val.reshape(n,len(t)),atol=1e-12)
    def test_bernstein_hull_and_temporal_cache(self):
        x=interp_nodes(6);vals=np.array([x*x+1,(x-.3)**2-.02]);c=bernstein_coeff(vals,x);a,b=split_mid(c);q=np.linspace(0,1,101)
        assert_allclose(c@bernstein_matrix(q,6).T,np.array([q*q+1,(q-.3)**2-.02]),atol=1e-12)
        assert_allclose(a@bernstein_matrix(q,6).T,c@bernstein_matrix(q*.5,6).T,atol=1e-12)
        assert_allclose(b@bernstein_matrix(q,6).T,c@bernstein_matrix(.5+q*.5,6).T,atol=1e-12)
        self.assertTrue(np.all(hull_lower(c)<=np.min(c@bernstein_matrix(q,6).T,axis=1)+1e-12))
        self.assertEqual(len(set(DENSE)&set(AUDIT)),0);self.assertTrue(set(BASE)<=set(DENSE))
        self.assertTrue(set(np.r_[0.,DENSE,AUDIT,1.])<=set(time_cache(np.array([0.,1.]))))
    def test_separation_soft_dual(self):
        A=np.eye(2);b=np.array([[1.],[2.]]);T=np.ones((1,1));a=np.zeros(2);c0=np.zeros(2)
        c,log=separate(A,b,T,a,c0,np.eye(2),np.array([0,1]),tol=1e-9,elastic=1e8)
        assert_allclose(c[:,0],[1,2],atol=1e-6);self.assertEqual(log['active_rows'],2)
    def test_space_time_manufactured(self):
        # c(t)=t under unit forcing; all margins nonnegative.
        x=np.linspace(-1,1,24);V=np.ones((len(x),1));L=np.zeros_like(V);mesh=np.array([0.,.25,.5,1.]);t=np.unique(np.r_[time_cache(mesh),.33])
        class Data:
            A=np.ones((4,1));Aprice=A[:1];groups=np.arange(4)
            def rhs(self,t):return np.zeros((4,len(t)))
        f=lambda t:np.ones((len(x),len(t)))
        z,dz,m=solve10(V,L,np.ones(len(x)),np.zeros(len(x)),t,Data(),np.ones(1),mesh=mesh,Ffun=f)
        assert_allclose(z[0],t,atol=1e-12);assert_allclose(dz[0],1,atol=1e-11)
        self.assertEqual(m['shape_infeasible_slabs'],0);self.assertEqual(m['price_infeasible_slabs'],0)
        self.assertEqual(len(m['slabs']),3)
        z,dz,m=solve10(V,L,np.ones(len(x)),np.zeros(len(x)),t,Data(),np.ones(1),mesh=mesh,Ffun=lambda t:-f(t),mode='price_dense')
        self.assertGreaterEqual(np.min(z[0]),-1e-7)
        self.assertEqual(m['price_infeasible_slabs'],0);self.assertGreater(m['repair_sum'],0)

if __name__=='__main__':unittest.main()
