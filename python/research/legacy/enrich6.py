"""Stage 6 repeated shifted-inverse actions in an enriched working bank."""
import numpy as np
from scipy import linalg as la
from paper1_core import svd_basis

SHIFTS=(1.,4.,16.,64.,256.,1024.)
def repeated(V,L,w,payoff,Vv,Lv,payoffv,shifts=SHIFTS,powers=3):
    """Return raw-working coefficients of repeated sigma(L+sigma I)^-1 h.
    A fixed weighted full-operator LS factorization per shift; coefficient
    recurrence; no reference solution nor validation prices. Validation
    defects are diagnostic only, using the prescribed payoff and actions.
    """
    W=svd_basis(V,L,w,V.shape[1],.03,1e-11)
    A,B=V@W,L@W;Av,Bv=Vv@W,Lv@W
    sw=np.sqrt(w/len(w));normal=max(np.sqrt(np.mean(payoff**2)),1e-300)
    h=payoff/normal;hv=payoffv/normal;out=[];records=[]
    for sig in shifts:
        mat=(B+sig*A)*sw[:,None]
        sc=np.maximum(la.norm(mat,axis=0),1e-300)
        U,s,T=la.svd(mat/sc,full_matrices=False)
        keep=s>s[0]*1e-12
        X=(T[keep].T/s[keep])/sc[:,None]
        target=sig*h;tv=sig*hv
        for j in range(1,powers+1):
            coeff=X@(U[:,keep].T@(sw*target))
            fit=(B+sig*A)@coeff-target
            fv=(Bv+sig*Av)@coeff-tv
            records.append(dict(shift=sig,power=j,solve_rank=int(keep.sum()),
                train_defect=la.norm(sw*fit)/max(la.norm(sw*target),1e-300),
                validation_defect=la.norm(fv)/max(la.norm(tv),1e-300)))
            out.append(W@coeff)
            target=sig*(A@coeff);tv=sig*(Av@coeff)
    return np.column_stack(out),records

def compress(V,L,w,cap,B=None):
    """Graph-compress original columns or supplied linear combinations."""
    if B is None:return svd_basis(V,L,w,cap,.03,1e-10)
    return B@svd_basis(V@B,L@B,w,cap,.03,1e-10)
