"""Finite sampled-value energy and exact discrete perturbation diagnostics."""
import numpy as np
from scipy import linalg as la

def value_diagnostic(sol):
    Q,R=la.qr(sol.A,mode='economic')
    s=la.svdvals(R)
    if s[-1]<=s[0]*1e-12:raise la.LinAlgError('sampled value coordinates unresolved')
    # x=R z; x'=-Q^T B R^-1 x + Q^T residual
    G=-la.solve_triangular(R.T,(Q.T@sol.B).T,lower=True).T
    mu=la.eigvalsh((G+G.T)/2)[-1]
    alpha=la.eigvals(G).real.max()
    return R,dict(value_sigma_min=s[-1],value_condition=s[0]/s[-1],value_log_norm=mu,value_spectral_abscissa=alpha)

def march_diagnostic(sol):
    R,d=value_diagnostic(sol);r=sol.r
    P=np.eye(r);Pv=np.eye(r);W=np.zeros((r,r));Wv=np.zeros((r,r))
    gp=gv=1.;ag=av=0.;local=0.;fac={};rows=[]
    for j,dt in enumerate(np.diff(sol.mesh)):
        key=round(dt,15)
        if key not in fac:
            X,U,_=sol.cache[key]
            K=np.einsum('k,kij->ij',sol.end,(X@U.T).reshape(sol.p,r,-1))
            B0=(np.sqrt(sol.wt[:,None,None])*(-sol.B)[None,:,:]).reshape(-1,r)
            H=np.eye(r)+K@B0
            Hv=la.solve_triangular(R.T,(R@H).T,lower=True).T
            Kv=R@K/np.sqrt(dt)
            fac[key]=(H,Hv,K/np.sqrt(dt),Kv)
        H,Hv,K,Kv=fac[key]
        P=H@P;Pv=Hv@Pv
        W=H@W@H.T+K@K.T;Wv=Hv@Wv@Hv.T+Kv@Kv.T
        x=la.svdvals(P)[0];y=la.svdvals(Pv)[0]
        u=np.sqrt(max(0.,la.eigvalsh((W+W.T)/2)[-1]));v=np.sqrt(max(0.,la.eigvalsh((Wv+Wv.T)/2)[-1]))
        local=max(local,la.svdvals(Hv)[0]);gp=max(gp,x);gv=max(gv,y);ag=max(ag,u);av=max(av,v)
        rows.append(dict(slab=j,time=sol.mesh[j+1],graph_prefix_gain=x,value_prefix_gain=y,graph_forcing_gain=u,value_forcing_gain=v))
    return dict(**d,peak_graph_prefix_gain=gp,peak_value_prefix_gain=gv,peak_graph_forcing_gain=ag,peak_value_forcing_gain=av,max_local_value_gain=local,terminal_value_prefix_gain=y,terminal_value_forcing_gain=v),rows
