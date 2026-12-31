"""Reference-blind global convex combination in two actual residual budgets.

Optimize weighted mean squared shape slack on separate screening states
over the simplex of price-feasible continuous trajectories. Both residual
quadratic forms are exact for the specified independent sampled quadratures.
No price reference labels and no claim of continuum certification.
"""
import numpy as np
from scipy.optimize import minimize
from shape10 import spot_derivatives,delta_cap,convex_measure,weights
from recover11 import max_step

def shape_gaps(P,x,t,assets,d,g):
    j=np.flatnonzero(np.asarray(t)>0)
    w=weights(P,assets);scale=np.maximum(abs(w),1e-10)[None,:,None]
    sd=d*np.sign(w)[None,:,None]
    C=convex_measure(P,x,assets,d,g)
    return np.stack(((-sd/scale)[:,:,j],((sd-delta_cap(P,x,t,assets))/scale)[:,:,j],(-C/scale)[:,:,j])).reshape(3,-1)

def normalized_gaps(gaps,floor=1e-5):
    """gaps shape (candidate, group, points); reference baseline only."""
    scales=np.maximum(np.sqrt(np.mean(np.maximum(gaps[0],0)**2,axis=1)),floor)
    return (gaps/scales[None,:,None]).reshape(len(gaps),-1).T,scales

def shape_objective(G,w):
    x=np.maximum(G@w,0)
    return float(np.mean(x*x)),2*G.T@x/len(x)

def residual_gram(residuals):
    # Each column is a vector already weighted by space/time quadrature.
    V=np.column_stack(residuals)
    return V.T@V

def select11(grams,G,budget=.10):
    """Convex program over simplex, exact quadratic sampled residual caps."""
    k=G.shape[1];e=np.zeros(k);e[0]=1.
    H=np.array([A/max(A[0,0],1e-300) for A in grams]);cap=(1+budget)**2
    cons=[{'type':'eq','fun':lambda w:np.sum(w)-1,'jac':lambda w:np.ones(k)}]
    for A in H:
        cons.append({'type':'ineq','fun':lambda w,A=A:cap-w@A@w,'jac':lambda w,A=A:-2*A@w})
    fit=minimize(lambda w:shape_objective(G,w),e,method='SLSQP',jac=True,bounds=[(0.,1.)]*k,
                 constraints=cons,options={'maxiter':180,'ftol':1e-12})
    w=np.maximum(fit.x,0);ok=np.isfinite(w).all() and w.sum()>0
    if not ok:w=e.copy()
    else:w/=w.sum()
    # Robust feasible projection along segment to baseline. This is
    # one-dimensional exact in each PSD Gram, not a triangle bound.
    alpha=1.
    for A in H:
        val,Q=np.linalg.eigh((A+A.T)/2);V=np.sqrt(np.maximum(val,0))[:,None]*Q.T
        alpha=min(alpha,max_step(V@e,V@(w-e),1+budget))
    w=e+alpha*(w-e);v0=shape_objective(G,e)[0];v=shape_objective(G,w)[0]
    ratios=np.sqrt(np.maximum(np.einsum('i,gij,j->g',w,H,w),0))
    fallback=bool(not ok or v>v0+1e-11 or ratios.max()>1+budget+1e-8)
    if fallback:w=e.copy();ratios=np.ones(len(H));v=v0
    info=dict(screen_initial=v0,screen_final=v,screen_ratio=v/max(v0,1e-300),residual_budget=budget,
       mu_ratio=float(ratios[0]),transport_ratio=float(ratios[1]),opt_success=bool(fit.success),opt_iterations=int(fit.nit),
       fallback=fallback,feasible_shrink=alpha)
    return w,info

def coverage_gaps(gaps,scales,floor=1e-5):
    """Convex reweighting of squared hinge slack; emphasizes baseline near-zero
    margins, but does NOT directly minimize the nonconvex violation count.
    Per-group renormalization ensures each baseline contributes at most one.
    """
    g=gaps.reshape(len(gaps),3,-1)
    weight=1/np.maximum(abs(g[0]),floor)
    norm=np.maximum(np.sqrt(np.mean(weight*np.maximum(g[0],0)**2,axis=1)),np.sqrt(floor))
    return (g*np.sqrt(weight)[None,:,:]/norm[None,:,None]).reshape(len(g),-1).T,norm,weight
