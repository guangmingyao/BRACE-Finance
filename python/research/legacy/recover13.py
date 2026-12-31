"""Multi-design-law residual-limited guard continuation, same continuous
Legendre slab strong-residual system, exact incoming trace."""
import numpy as np
from recover12 import Recovery12
from recover10 import separate

def cap_fraction(a,b,groups,weights,cap=1.10):
    """Maximum fraction in [0,1] with each group's residual norm <= cap
    times the free-continuation norm. Quadratic along the affine segment."""
    alpha=1.;stats=[]
    for g in np.unique(groups):
        r=a[groups==g];d=b[groups==g];w=weights[None,:]/len(r)
        A=float(np.sum(w*d*d));B=float(np.sum(w*r*d));C=float(np.sum(w*r*r))
        threshold=(cap*cap-1)*C
        if A+2*B<=threshold:root=1.
        else:
            lo=0.;hi=1.
            for _ in range(48):
                mid=(lo+hi)/2
                if A*mid*mid+2*B*mid<=threshold:lo=mid
                else:hi=mid
            root=lo
        alpha=min(alpha,root);stats.append((g,A,B,C))
    vals=[(int(g),float(np.sqrt(max(C,0.))),float(np.sqrt(max(C+2*B*alpha+A*alpha*alpha,0.)))) for g,A,B,C in stats]
    return alpha,vals

class Recovery13(Recovery12):
    def __init__(self,V,L,mesh,groups):
        self.V=V;self.L=L;self.groups=np.asarray(groups)
        super().__init__(V,L,np.ones(len(V)),mesh)
    def prepare_full(self,F):
        f=np.array([F(l+self.q*(h-l)) for l,h in zip(self.mesh[:-1],self.mesh[1:])])
        return f,np.array([self.Q.T@(self.sw[:,None]*a) for a in f])
    def solve_budget(self,full,projected,guard,bc,ba,repair,cap=1.10):
        a=np.zeros(self.r);tr=[];cs=[];logs=[];gp=guard@repair
        assert gp.min()>0
        for j,dt in enumerate(np.diff(self.mesh)):
            X,U,_=self.cache[round(dt,15)]
            rhs=(np.sqrt(self.wt[:,None])*(projected[j]-self.B@a[:,None]).T).ravel()
            c0=(X@(U.T@rhs)).reshape(self.p,self.r).T
            c1,_=separate(guard,bc[j],self.TC,a,c0.T.ravel(),X,np.zeros(len(guard),int),tol=1e-7,rounds=6)
            gap=bc[j]-guard@(a[:,None]+c1@self.TC.T)
            amount=max(0.,float(np.max(gap/(gp[:,None]*self.TC[None,:,0]))))
            if amount>0:c1[:,0]+=(amount+1e-14)*repair
            d=c1-c0
            R0=self.V@(c0@self.D.T/dt)+self.L@(a[:,None]+c0@self.T.T)-full[j]
            dR=self.V@(d@self.D.T/dt)+self.L@(d@self.T.T)
            alpha,stats=cap_fraction(R0,dR,self.groups,self.wt,cap)
            c=c0+alpha*d
            gap0=np.maximum(bc[j]-guard@(a[:,None]+c0@self.TC.T),0)
            g=np.maximum(bc[j]-guard@(a[:,None]+c@self.TC.T),0);ga=np.maximum(ba[j]-guard@(a[:,None]+c@self.TA.T),0)
            logs.append(dict(slab=j,alpha=alpha,guard_max=g.max(),audit_max=ga.max(),guard_fraction=np.mean(g>1e-7),audit_fraction=np.mean(ga>1e-7),
              free_guard_rms=np.sqrt(np.mean(gap0*gap0)),accepted_guard_rms=np.sqrt(np.mean(g*g)),shift=amount,
              **{f'free_law{k}':v for k,v,z in stats},**{f'accepted_law{k}':z for k,v,z in stats}))
            tr.append(a.copy());cs.append(c.copy());a=a+c@self.end
        return np.array(tr),np.array(cs),logs
