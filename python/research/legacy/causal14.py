"""Causal all-interval endpoint gate: project only a violating outgoing map.
Exploratory after global gate analysis; exact implemented maps audited."""
import numpy as np
from scipy import linalg as la
from stabilize14 import Stabilizer14,interval_growth,LIMIT
from paper1_core import time_basis
class Causal14(Stabilizer14):
    def __init__(self,sol,limit=LIMIT):
        # Reuse the full residual-coordinate factorization and raw map
        # construction with identity gate (no singular truncation).
        super().__init__(sol,limit=1e300,caps=(np.inf,))
        self.limit=limit;self.local=[];self.fallback=False
        r=sol.r;prior=[]
        # A tiny slack protects verification of E J=I in finite precision.
        B=limit*(1-2e-7)
        for j,k in enumerate(self.keys):
            b=self.cache[k];H=b['Hm'].copy();D=np.eye(r);clips=0;updates=0
            # Include the new interval of length one and every prior suffix.
            # A left contraction cannot undo earlier constraints at this endpoint.
            products=[np.eye(r)]+prior
            for P in products:
                u,s,_=la.svd(H@P,full_matrices=False)
                if s[0]>B:
                    d=np.minimum(1.,B/np.maximum(s,1e-300));D0=(u*d)@u.T
                    D=D0@D;H=D0@H;clips+=int(np.sum(d<1));updates+=1
            delta=self.Mi@(D-np.eye(r))@self.M if updates else np.zeros((r,r))
            K=b['K']+b['J']@delta@b['H']
            actual=self.M@(np.eye(r)+self.E@K)@self.Mi
            prior=[actual@P for P in products]
            self.local.append(dict(D=delta,K=K,Hm=actual,clipped=clips,updates=updates))
        self.peak,self.worst,self.prefix,self.end,self.intervals=interval_growth([q['Hm'] for q in self.local])
        if self.peak>np.log10(limit)+1e-9:
            # Never claim a failed finite-precision bound. Fall back to
            # the pre-existing global gate, explicitly record fallback.
            fallback=Stabilizer14(sol,limit=limit)
            self.local=[dict(fallback.chosen[k],updates=int(fallback.chosen[k]['clipped']>0)) for k in self.keys]
            self.peak,self.worst,self.prefix,self.end,self.intervals=interval_growth([q['Hm'] for q in self.local])
            self.fallback=True
        assert self.peak<=np.log10(limit)+1e-9
    def selected(self,j,k):return self.local[j]
    def diagnostics(self,gated=True):
        if not gated:return super().diagnostics(False)
        r=self.sol.r;T=time_basis(np.linspace(0.,1.,9),self.sol.p)[0]
        interior=1.;step=1.;rho=0.
        for q in self.local:
            H=q['Hm'];step=max(step,float(la.svdvals(H)[0]));rho=max(rho,float(np.max(abs(la.eigvals(H)))))
            for t in T:
                h=np.eye(r)+np.kron(t[None,:],np.eye(r))@q['K']
                interior=max(interior,float(la.svdvals(self.M@h@self.Mi)[0]))
        return dict(interval_log10=self.peak,interval_start=self.worst[0],interval_end=self.worst[1],
                    prefix_log10=self.prefix,final_log10=self.end,step_norm=step,step_rho=rho,interior_step_norm=interior,
                    cap=self.limit,clipped_directions=sum(q['clipped'] for q in self.local),
                    changed_slabs=sum(q['updates']>0 for q in self.local),endpoint_projections=sum(q['updates'] for q in self.local),
                    fallback=int(self.fallback),graph_condition=self.graph_cond)
