"""Frozen stage-1 European option models, all prices in units of K0=100.
Only payoff and operator data are exposed to the PDE solver.
"""
from dataclasses import dataclass
import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc

CASES = ('F1','F2','F3','F4','F5')
CORRELATIONS = ('equicorrelation','independent','ar1','signed')
DIMS = (1,2,4,8,16,32,50,100)
TIMES = np.array([0., .01, .05, .25, .5, 1.])
SEEDS = (42,142,242)

@dataclass
class Model:
    case: str
    d: int
    correlation: str = 'equicorrelation'
    def __post_init__(self):
        if self.case not in CASES: raise ValueError('unknown payoff')
        if self.d < 1 or (self.case=='F1' and self.d!=1) or (self.case!='F1' and self.d<2) or (self.case=='F5' and self.d%2):
            raise ValueError('inadmissible dimension for payoff')
        if self.correlation not in CORRELATIONS: raise ValueError('unknown correlation')
        self.r = .03
        self.T = 1.
        self.K0 = 100.
        # Same unchanging heterogeneity pattern for all d.
        i=np.arange(self.d)
        self.vol = .18+.02*(i%8)
        self.div = .005*(i%5)
        self.w = np.full(self.d,1/self.d)
        if self.correlation=='equicorrelation': self.rho=.65*np.eye(self.d)+.35*np.ones((self.d,self.d))
        elif self.correlation=='independent': self.rho=np.eye(self.d)
        elif self.correlation=='ar1': self.rho=.6**np.abs(i[:,None]-i[None,:])
        else:
            a=.55*(-1.)**i
            self.rho=np.diag(1-a*a)+np.outer(a,a)
        self.C=self.rho*self.vol[:,None]*self.vol[None,:]
        self.b=self.r-self.div-.5*self.vol**2
        self.strike={'F1':1.,'F2':1.,'F3':1.,'F4':1.35,'F5':.1}[self.case]
        self.signed_w=np.r_[np.full(self.d//2,2/self.d),np.full(self.d-self.d//2,-2/self.d)]
    def intrinsic(self,x):
        x=np.asarray(x)
        if self.case in ('F1','F2'): return np.exp(x@self.w)-self.strike
        s=np.exp(x)
        if self.case=='F3': return s@self.w-self.strike
        if self.case=='F4': return np.max(s,axis=-1)-self.strike
        return s@self.signed_w-self.strike
    def payoff(self,x): return np.maximum(self.intrinsic(x),0.)
    def gaussian_factor(self):
        # Largest eigenvalue first: PCA for independent reference integration.
        lam,Q=np.linalg.eigh(self.C)
        return Q[:,::-1]*np.sqrt(lam[::-1])

def sobol_normal(d,n,seed):
    power=int(np.log2(n))
    if 2**power!=n: raise ValueError('Sobol point count must be a power of two')
    u=qmc.Sobol(d,scramble=True,seed=seed).random_base2(power)
    return ndtri(np.clip(u,1e-15,1-1e-15))

def states(d,n,seed):
    # Frozen evaluation distribution: common log-moneyness shift and
    # idiosyncratic state variation; distinct from return covariance.
    z=sobol_normal(d+1,n,seed)
    return .20*z[:,0,None]+.20*z[:,1:]
