import numpy as np
from scipy import linalg as la
from scipy.stats import multivariate_normal
from scipy.special import logsumexp
from numpy.testing import assert_allclose
from types import SimpleNamespace
from models import Model,states
from proxy12 import PartialMaxLift
from maxlift9 import MaxLift
from source12 import CachedSource12,plan_edges,initial_edges
from recover12 import Recovery12
from audit_trajectory10 import eval_trajectory
from estimator12 import TransportMixture,estimate,time_grid
from budget12 import choose,scores
from recovery8 import mesh8
from paper1_core import time_basis

def test_zero_factor_and_covariance():
    P=Model('F4',8);x=states(8,16,42);t=[0.,.0001,.01,.5,1.]
    a=PartialMaxLift(P,x,0,order=40);b=MaxLift(P,x,40)
    for u,v in zip(a.fields(t),b.fields(t)):assert_allclose(u,v,atol=1e-13,rtol=1e-11)
    c=PartialMaxLift(P,x,.75);assert_allclose(np.diag(c.cp),np.diag(P.C))
    assert_allclose(c.cp-np.diag(np.diag(c.cp)),.75*(P.C-np.diag(np.diag(P.C))))
    assert np.min(la.eigvalsh(c.cp))>0;assert_allclose(c.values([0])[:,0],P.payoff(x))
def test_finite_factor_full_residual():
    P=Model('F4',4);x=states(4,8,42);t=.04;dt=1e-5;h=1e-4
    def f(x,t):return PartialMaxLift(P,x,.75,4,64).values([t])[:,0]
    v=f(x,t);R=(f(x,t+dt)-f(x,t-dt))/(2*dt)+P.r*v
    for i in range(P.d):
        e=np.eye(P.d)[i]*h;R-=P.b[i]*(f(x+e,t)-f(x-e,t))/(2*h)+.5*P.C[i,i]*(f(x+e,t)+f(x-e,t)-2*v)/h**2
        for j in range(i):
            g=np.eye(P.d)[j]*h
            R-=P.C[i,j]*(f(x+e+g,t)-f(x+e-g,t)-f(x-e+g,t)+f(x-e-g,t))/(4*h*h)
    lift=PartialMaxLift(P,x,.75,4,64);a,b=lift.residual_parts([t]);r=lift.residual([t])
    assert_allclose(r,a+b,atol=1e-14);assert_allclose(r[:,0],R,atol=2e-7)
    assert np.max(abs(b))>1e-5
    high=PartialMaxLift(P,x,.75,20,64).residual_parts([t])[1];assert np.max(abs(high))<np.max(abs(b))
def test_analytic_proxy_greeks():
    P=Model('F4',4);x=states(4,16,25);t=[.04,.25,1.];h=1e-4
    f=lambda y:PartialMaxLift(P,y,.5,6,64).values(t)
    l=PartialMaxLift(P,x,.5,6,64);D,G=l.all_greeks(t,[0,2]);v=f(x)
    for k,i in enumerate([0,2]):
        shift=np.eye(P.d)[i]*h;u,w=f(x+shift),f(x-shift);dx=(u-w)/(2*h);dxx=(u+w-2*v)/h**2
        S=np.exp(x[:,i,None]);assert_allclose(D[:,k],dx/S,atol=2e-7);assert_allclose(G[:,k],(dxx-dx)/S**2,atol=3e-6)
def test_scaled_cache_exact_log_polynomial():
    class Fake:
        x=np.zeros((3,1))
        def residual(self,t):
            t=np.asarray(t);return -(np.arange(1,4)[:,None]+np.log(t)[None,:]**3)/np.sqrt(t)
    f=Fake();edges,rows=plan_edges(f,5);assert len(edges)==len(initial_edges())
    c=CachedSource12(f,edges,5);assert c.npoints==101
    t=np.geomspace(1e-7,1,81);assert_allclose(c(t),-f.residual(t),rtol=3e-13,atol=1e-10)
def test_actual_cache_audit():
    P=Model('F4',4);x=states(4,16,87);l=PartialMaxLift(P,x,.75,4,40)
    e,_=plan_edges(l);c=CachedSource12(l,e);assert c.npoints<=121
    absr,rel,_=c.audit(np.geomspace(1e-5,1,23));assert np.all(np.isfinite(rel));assert np.max(absr)<5e-5
def test_recovery_exact_continuity():
    V=np.ones((8,1));L=.2*V;w=np.ones(8);mesh=np.linspace(0,1,5)
    s=Recovery12(V,L,w,mesh);F=s.prepare(lambda t:V@(1+.2*t)[None,:])
    bc=np.full((4,8,4),-10.);tr,cs,log=s.solve(F,V,bc,bc,np.ones(1),True)
    t=np.linspace(0,1,51);z,dz=eval_trajectory(mesh,tr,cs,t)
    assert_allclose(z[0],t,atol=2e-12);assert_allclose(dz,1,atol=2e-12)
    T=time_basis(np.array([1.]),6)[0][0];assert_allclose(tr[:-1]+cs[:-1]@T,tr[1:],atol=1e-13)
def test_density_ratio_against_scipy():
    P=Model('F5',8);m=TransportMixture(P,16,42);S=.04*(np.eye(P.d)+np.ones((P.d,P.d)));vs=np.array([.03,.36,.89])
    l=lambda v:multivariate_normal.logpdf(m.x,v*P.b,S+v*P.C)
    q=logsumexp(np.column_stack([l(z) for z in m.levels]),axis=1)-np.log(len(m.levels))
    assert_allclose(m.weights(vs),np.exp(np.column_stack([l(z) for z in vs])-q[:,None]),atol=1e-13,rtol=1e-12)
def test_constant_signed_duhamel():
    P=SimpleNamespace(d=2,b=np.zeros(2),C=np.zeros((2,2)),r=.03);mix=TransportMixture(P,16,42)
    ts=np.array([.01,.05,.25,.5,1.]);qt,qw=time_grid(mesh8('dyadic'),ts,4)
    rows=estimate(P,mix,qt,qw,np.full((len(mix.x),len(qt)),-2.),ts)
    for r,t in zip(rows,ts):
        exact=2*(-np.expm1(-P.r*t))/P.r
        assert_allclose(r['transport_bound'],exact,rtol=1e-13);assert_allclose(r['signed_bias'],-exact,rtol=1e-13)
        assert_allclose(r['ess_min'],len(mix.x))
def test_budget_selection_limits():
    m=[(np.ones(4),np.zeros(4),4*np.ones(4),np.ones(4)/4)]
    a,hi,g0,g1,r=choose(m,np.ones(3),np.ones(3))
    assert_allclose(hi,np.sqrt(1.1**2-1)/2,rtol=1e-12);assert a<=hi+1e-12 and g1<g0;assert r.max()<=1.1+1e-12

def load_tests(loader,tests,pattern):
    import unittest
    return unittest.TestSuite(unittest.FunctionTestCase(f) for name,f in globals().items() if name.startswith('test_') and callable(f))
