"""Measure-aligned Duhamel estimator on the unbounded log-price domain.
For error e=u_hat-u, exact trace, R=(d_tau+L)u_hat:
 E_mu e(t)=int exp(-r(t-s)) E_mu_(t-s) R(s) ds;
 ||e(t)||_mu <= int exp(-r(t-s)) ||R(s)||_mu_(t-s) ds.
mu_v = N(v b, Sigma+v C), Sigma=.04(I+11^T).
Population statements; finite quadrature and RQMC estimates NOT certificates.
"""
import numpy as np
from scipy import linalg as la
from scipy.special import logsumexp
from models import sobol_normal
from recovery8 import quadrature_grid

class TransportMixture:
    def __init__(self,P,n=32,seed=42,levels=(0.,.25,.5,1.)):
        self.P=P;self.levels=np.asarray(levels)
        S=.04*(np.eye(P.d)+np.ones((P.d,P.d)))
        self.L=la.cholesky(S,lower=True)
        B=la.solve_triangular(self.L,P.C,lower=True);B=la.solve_triangular(self.L,B.T,lower=True).T
        self.eig,Q=la.eigh((B+B.T)/2);self.Q=Q
        self.bp=Q.T@la.solve_triangular(self.L,P.b,lower=True)
        self.x=np.vstack([v*P.b+sobol_normal(P.d,n,seed+101*i)@la.cholesky(S+v*P.C,lower=True).T for i,v in enumerate(levels)])
        self.y=la.solve_triangular(self.L,self.x.T,lower=True).T@Q
        self.logq=logsumexp(self.logdensity(self.levels),axis=1)-np.log(len(levels))
    def logdensity(self,v):
        v=np.atleast_1d(v);var=1+v[:,None]*self.eig;d=self.y[:,None,:]-v[None,:,None]*self.bp
        return -.5*(np.log(var).sum(1)[None,:]+np.sum(d*d/var[None,:,:],axis=2))
    def weights(self,v):return np.exp(self.logdensity(v)-self.logq[:,None])

def estimate(P,mix,qt,qw,res,ts):
    rows=[]
    for t in ts:
        mask=qt<t;s=qt[mask];R=res[:,mask];v=t-s;W=mix.weights(v);W0=mix.weights([0.]);W1=mix.weights([t]);wt=qw[mask]*np.exp(-P.r*v)
        def mom(W):
            return float(np.sqrt(np.mean(W*R*R,axis=0))@wt),float(np.mean(W*R,axis=0)@wt)
        tr,sg=mom(W);fixed,sg0=mom(W0);terminal,_=mom(W1)
        mass=W.mean(0);ess=W.sum(0)**2/np.sum(W*W,axis=0)
        rows.append(dict(tau=t,transport_bound=tr,signed_bias=sg,fixed_bound=fixed,fixed_signed_bias=sg0,terminal_bound=terminal,
                        mass_min=float(mass.min()),mass_max=float(mass.max()),ess_min=float(ess.min()),ess_median=float(np.median(ess)),n_states=len(mix.x)))
    return rows

def time_grid(mesh,ts,order=3):
    edges=np.unique(np.r_[mesh,ts]);return quadrature_grid(edges,order)
