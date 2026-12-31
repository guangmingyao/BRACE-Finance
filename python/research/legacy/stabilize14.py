"""Endpoint-controlled continuous residual recovery, with exact sampled
all-subinterval homogeneous propagation audit. No price labels."""
import numpy as np
from scipy import linalg as la
from graph13 import graph
from recover13 import Recovery13,cap_fraction
from recover10 import separate
from paper1_core import time_basis

CAPS=(np.inf,4.,2.,1.5,1.2,1.05,1.)
LIMIT=10.

def interval_growth(mats,stop=None):
    """Maximum graph-norm product over every contiguous slab interval.
    Rescale each product by its spectral norm to avoid overflow. Includes
    length-zero identity. If stop is supplied returns early on violation."""
    n=len(mats);r=mats[0].shape[0]
    peak=0.;worst=(0,0);prefix=0.;end=0.;logs=[]
    for i in range(n):
        z=np.eye(r);v=0.
        for j in range(i,n):
            z=mats[j]@z
            s=float(la.svdvals(z)[0])
            if s==0:
                v=-np.inf;break
            z/=s;v+=np.log10(s)
            if v>peak:peak=v;worst=(i,j+1)
            if i==0:prefix=max(prefix,v);end=v
            logs.append((i,j+1,v))
            if stop is not None and peak>np.log10(stop)+1e-10:return peak,worst,prefix,end,logs
    return peak,worst,prefix,end,logs

class Stabilizer14:
    def __init__(self,solver,limit=LIMIT,caps=CAPS):
        self.sol=solver;self.limit=limit;self.keys=[round(dt,15) for dt in np.diff(solver.mesh)]
        r=solver.r
        _,s,vt=la.svd(graph(solver.V,solver.L),full_matrices=False)
        if s[-1]<s[0]*1e-12:raise ValueError("recovery graph rank numerically unresolved")
        self.M=s[:,None]*vt;self.Mi=vt.T/s[None,:];self.graph_cond=float(s[0]/s[-1])
        E=self.E=np.kron(solver.end[None,:],np.eye(r))
        self.cache={}
        for k,(X,U,n) in solver.cache.items():
            # slope of all temporal coefficients in incoming vector
            K=X@(U.T@(-np.kron(np.sqrt(solver.wt)[:,None],solver.B)))
            H=np.eye(r)+E@K
            A=E@X
            # minimum residual-coordinate endpoint displacement
            J=X@la.pinv(A,rtol=1e-12)
            if not np.allclose(E@J,np.eye(r),rtol=1e-7,atol=3e-8):
                raise ValueError("endpoint displacement rank loss")
            N=la.null_space(A,rcond=1e-12)
            Xn=X@N
            Hm=self.M@H@self.Mi
            u,sv,vh=la.svd(Hm,full_matrices=False)
            self.cache[k]=dict(K=K,H=H,Hm=Hm,J=J,Xn=Xn,u=u,s=sv)
        self.raw_peak,self.raw_worst,self.raw_prefix,self.raw_end,_=interval_growth([self.cache[k]['Hm'] for k in self.keys])
        self.attempts=[]
        for cap in caps:
            # The exact implemented homogeneous map including the endpoint
            # displacement pseudoinverse is used, not a nominal clipped map.
            chosen={}
            for k,b in self.cache.items():
                q=np.ones(r) if np.isinf(cap) else np.minimum(1.,cap/np.maximum(b['s'],1e-300))
                if np.all(q==1):D=np.zeros((r,r))
                else:D=self.Mi@((b['u']*(q-1))@b['u'].T)@self.M
                K=b['K']+b['J']@D@b['H']
                H=np.eye(r)+E@K
                Hm=self.M@H@self.Mi
                chosen[k]=dict(D=D,K=K,Hm=Hm,clipped=int(np.sum(q<1)))
            peak,worst,prefix,end,_=interval_growth([chosen[k]['Hm'] for k in self.keys],stop=limit)
            self.attempts.append(dict(cap=float(cap),peak_log10=float(peak),accepted=int(peak<=np.log10(limit)+1e-10)))
            if self.attempts[-1]['accepted']:
                self.cap=cap;self.chosen=chosen;break
        else:raise RuntimeError("no feasible homogeneous gate")
        self.peak,self.worst,self.prefix,self.end,self.intervals=interval_growth([self.chosen[k]['Hm'] for k in self.keys])
        if self.peak>np.log10(limit)+1e-9:raise AssertionError("gate verification failed")

    def diagnostics(self,gated):
        h=[self.chosen[k]['Hm'] if gated else self.cache[k]['Hm'] for k in self.keys]
        peak,worst,prefix,end=(self.peak,self.worst,self.prefix,self.end) if gated else (self.raw_peak,self.raw_worst,self.raw_prefix,self.raw_end)
        # Audit interior homogeneous response at 9 equally spaced nodes.
        T=time_basis(np.linspace(0.,1.,9),self.sol.p)[0]
        interior=1.;step=1.;rho=0.
        for k in set(self.keys):
            b=self.cache[k];K=self.chosen[k]['K'] if gated else b['K']
            for t in T:
                H=np.eye(self.sol.r)+np.kron(t[None,:],np.eye(self.sol.r))@K
                interior=max(interior,float(la.svdvals(self.M@H@self.Mi)[0]))
            H=self.chosen[k]['Hm'] if gated else b['Hm']
            step=max(step,float(la.svdvals(H)[0]));rho=max(rho,float(np.max(abs(la.eigvals(H)))))
        return dict(interval_log10=peak,interval_start=worst[0],interval_end=worst[1],
                    prefix_log10=prefix,final_log10=end,step_norm=step,step_rho=rho,interior_step_norm=interior,
                    cap=self.cap if gated else float('inf'),clipped_directions=sum(self.chosen[k]['clipped'] for k in self.keys) if gated else 0,
                    graph_condition=self.graph_cond)

    def selected(self,j,k):return self.chosen[k]

    def solve(self,full,projected,guard,bc,ba,mode='gate'):
        """Full affine damping (gate), slope-only ablation (hom_gate),
        endpoint-preserving guard repair (gate_budget), or original free."""
        sol=self.sol;r=sol.r;p=sol.p;E=self.E
        a=np.zeros(r);tr=[];cs=[];logs=[]
        for j,k in enumerate(self.keys):
            dt=sol.mesh[j+1]-sol.mesh[j];X,U,_=sol.cache[k];b=self.cache[k];q=self.selected(j,k)
            rhs=(np.sqrt(sol.wt[:,None])*(projected[j]-sol.B@a[:,None]).T).ravel()
            c0=X@(U.T@rhs);base_end=a+E@c0
            if mode=='free':delta=np.zeros(r)
            elif mode=='hom_gate':delta=q['D']@b['H']@a
            else:delta=q['D']@base_end
            c1=(c0+b['J']@delta).reshape(p,r).T
            end0=a+c1@sol.end
            res0=sol.V@(c1@sol.D.T/dt)+sol.L@(a[:,None]+c1@sol.T.T)-full[j]
            c=c1;alpha=0.;stats=[];active=0
            if mode=='gate_budget':
                # Endpoint constraint cannot be remedied by this interior repair;
                # exclude the endpoint from the elastic guard optimization.
                c2,info=separate(guard,bc[j,:,:-1],sol.TC[:-1],a,c1.T.ravel(),b['Xn'],np.zeros(len(guard),int),tol=1e-7,rounds=6)
                active=info['active_rows']
                d=c2-c1
                # remove roundoff endpoint component, ensuring same trajectory
                d=(d.T.ravel()-b['J']@(E@d.T.ravel())).reshape(p,r).T
                dr=sol.V@(d@sol.D.T/dt)+sol.L@(d@sol.T.T)
                alpha,stats=cap_fraction(res0,dr,sol.groups,sol.wt,1.1)
                c=c1+alpha*d
            g0=np.maximum(bc[j]-guard@(a[:,None]+c1@sol.TC.T),0)
            gg=np.maximum(bc[j]-guard@(a[:,None]+c@sol.TC.T),0)
            ga=np.maximum(ba[j]-guard@(a[:,None]+c@sol.TA.T),0)
            rr=sol.V@(c@sol.D.T/dt)+sol.L@(a[:,None]+c@sol.T.T)-full[j]
            rf=sol.V@(c0.reshape(p,r).T@sol.D.T/dt)+sol.L@(a[:,None]+c0.reshape(p,r).T@sol.T.T)-full[j]
            norm=lambda R:float(np.sqrt(np.mean(R*R@sol.wt)))
            logs.append(dict(slab=j,alpha=alpha,active_rows=active,raw_residual=norm(rf),gated_residual=norm(res0),accepted_residual=norm(rr),
                         endpoint_displacement=float(la.norm(self.M@delta)),guard_endpoint_defect=float(la.norm(self.M@(a+c@sol.end-end0))),
                         guard_before=float(np.sqrt(np.mean(g0*g0))),guard_after=float(np.sqrt(np.mean(gg*gg))),
                         guard_max=float(gg.max()),audit_max=float(ga.max()),endpoint_guard_max=float(gg[:,-1].max()),
                         **{f'free_law{i}':v for i,v,z in stats},**{f'accepted_law{i}':z for i,v,z in stats}))
            tr.append(a.copy());cs.append(c.copy());a=a+c@sol.end
        return np.asarray(tr),np.asarray(cs),logs
