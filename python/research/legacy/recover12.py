"""Continuous slab strong residual recovery; shared factorization per dt.
Coarse known-price guard constraints, independent time midpoint checks."""
import numpy as np
from scipy import linalg as la
from scipy.special import roots_legendre
from paper1_core import time_basis
from recovery5 import factor
from recover10 import BASE,separate
from audit_trajectory10 import eval_trajectory
AUDIT=(np.arange(4)+.5)/4

class Recovery12:
    def __init__(self,V,L,w,mesh,p=6):
        self.mesh=np.asarray(mesh);self.r=V.shape[1];self.p=p
        self.sw=np.sqrt(w/len(w));self.Q,R=la.qr(np.column_stack((V,L))*self.sw[:,None],mode='economic')
        self.A,self.B=R[:,:self.r],R[:,self.r:]
        z,wt=roots_legendre(max(12,2*p+2));self.q=(z+1)/2;self.wt=wt/2
        self.T,self.D=time_basis(self.q,p);self.end=time_basis(np.array([1.]),p)[0][0]
        self.TC=time_basis(BASE,p)[0];self.TA=time_basis(AUDIT,p)[0];self.cache={}
        for dt in np.diff(mesh):
            key=round(dt,15)
            if key not in self.cache:
                mat=np.kron(np.sqrt(self.wt[:,None])*self.D/dt,self.A)+np.kron(np.sqrt(self.wt[:,None])*self.T,self.B)
                self.cache[key]=factor(mat)
    def prepare(self,F):
        return np.array([self.Q.T@(self.sw[:,None]*F(l+self.q*(h-l))) for l,h in zip(self.mesh[:-1],self.mesh[1:])])
    def solve(self,forcing,guard,bc,ba,repair,lower=False):
        a=np.zeros(self.r);tr=[];cs=[];logs=[];gp=guard@repair
        assert gp.min()>0
        groups=np.zeros(len(guard),int)
        for j,dt in enumerate(np.diff(self.mesh)):
            X,U,_=self.cache[round(dt,15)]
            rhs=(np.sqrt(self.wt[:,None])*(forcing[j]-self.B@a[:,None]).T).ravel()
            c0=X@(U.T@rhs);c=c0.reshape(self.p,self.r).T;amount=0.;active=0
            if lower:
                c,info=separate(guard,bc[j],self.TC,a,c0,X,groups,tol=1e-7,rounds=6)
                active=info['active_rows']
                gap=bc[j]-guard@(a[:,None]+c@self.TC.T)
                amount=max(0.,float(np.max(gap/(gp[:,None]*self.TC[None,:,0]))))
                if amount>0:c[:,0]+=(amount+1e-14)*repair
            g=np.maximum(bc[j]-guard@(a[:,None]+c@self.TC.T),0)
            ga=np.maximum(ba[j]-guard@(a[:,None]+c@self.TA.T),0)
            logs.append(dict(slab=j,guard_max=float(g.max()),audit_max=float(ga.max()),guard_fraction=float(np.mean(g>1e-7)),audit_fraction=float(np.mean(ga>1e-7)),shift=amount,active_rows=active))
            tr.append(a.copy());cs.append(c.copy());a=a+c@self.end
        return np.array(tr),np.array(cs),logs
