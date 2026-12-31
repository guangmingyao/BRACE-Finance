"""Short-time smoothing features and residual-response inverse directions."""
import numpy as np
from scipy import linalg as la
from operator_basis import geometry,H
from paper1_core import svd_basis
from enrich6 import repeated,SHIFTS
from lift8 import LocalLift

SHORT_S=(.00002,.00008,.00032,.00128,.00512)
SHORT_E=(.0002,.0008)
FORCE_T=(.0001,.0005,.002,.01,.05,.25,1.)
def short_features(P,x):
    V=[];L=[];names=[]
    if P.case=='F4':
        # For switching, use static softmax surfaces and narrow strike smoothing.
        # No singular lift is asserted for the max.
        thetas=(.002,.005,.012)
    else:thetas=(None,)
    for theta in thetas:
        g,B,Q=geometry(P,x,theta)
        for e in (.0005,.0015):
            j=H(g,e);V.append(j.v);L.append(P.r*j.v-j.a);names.append(f'shortH({theta},{e})')
        for s in SHORT_S:
            for e in SHORT_E:
                if P.case=='F4' and s not in (.00032,.00128):continue
                j=H(g+s*B,(s*Q+e*e).sqrt());V.append(j.v);L.append(P.r*j.v-j.a);names.append(f'shortLocal({theta},{s},{e})')
    return np.column_stack(V),np.column_stack(L),names

def force_actions(V,L,w,P,x,Vv,Lv,xv,times=FORCE_T,powers=2):
    """Each forcing sample drives its own full-operator shifted inverse;
    one graph conditioning reused across all target residuals."""
    W=svd_basis(V,L,w,V.shape[1],.03,1e-11);A=V@W;B=L@W;Av=Vv@W;Bv=Lv@W
    sw=np.sqrt(w/len(w));Ft=-LocalLift(P,x).fields(times)[1];Fv=-LocalLift(P,xv).fields(times)[1]
    cols=[];diag=[]
    for j,t in enumerate(times):
        sig=1/t;target=Ft[:,j];targetv=Fv[:,j];scale=max(np.sqrt(np.mean(w*target**2)),1e-300)
        target/=scale;targetv/=scale
        mat=(B+sig*A)*sw[:,None];sc=np.maximum(la.norm(mat,axis=0),1e-300)
        U,s,T=la.svd(mat/sc,full_matrices=False);keep=s>s[0]*1e-12;X=(T[keep].T/s[keep])/sc[:,None]
        # sig is just a nonzero scaling of each resolvent, not an approximation
        # to the time propagator. Same scaling at every power.
        R=sig*target;Rv=sig*targetv
        for k in range(1,powers+1):
            c=X@(U[:,keep].T@(sw*R));cols.append(W@c)
            d=(B+sig*A)@c-R;dv=(Bv+sig*Av)@c-Rv
            diag.append(dict(time=t,shift=sig,power=k,train_defect=la.norm(sw*d)/max(la.norm(sw*R),1e-300),
                            validation_defect=la.norm(dv)/max(la.norm(Rv),1e-300)))
            R=sig*A@c;Rv=sig*Av@c
    return np.column_stack(cols),diag
