"""Independent exercise/switching-conditioned stress states.
Not used as the frozen validation distribution or for training.
"""
import numpy as np
from models import states
from sampling5 import direction,conditional_parameters,FLOOR

def stress_states(P,n,seed):
    raw=states(P.d,n,seed)
    if P.case=='F4':
        # Make top competing log spots very close, with half of max
        # spots near strike and half in the money.
        order=np.argsort(raw,axis=1);i,j=order[:,-1],order[:,-2]
        idx=np.arange(n);mid=(raw[idx,i]+raw[idx,j])/2
        random=np.random.default_rng(seed+13);gap=random.uniform(-.003,.003,n)
        # Shift *both* together, leaving other competitors no larger.
        raw[idx,i]=mid+gap/2;raw[idx,j]=mid-gap/2
        # Third spot cannot overtake the pair due to rounding on the
        # generated tie; cap other spots a small distance below the pair.
        cap=np.minimum(raw[idx,i],raw[idx,j])-.0001
        mask=np.ones(raw.shape,bool);mask[idx,i]=mask[idx,j]=False
        raw=np.where(mask,np.minimum(raw,cap[:,None]),raw)
        desired=np.log(P.strike)+np.r_[random.uniform(-.003,.003,n//2),random.uniform(.04,.20,n-n//2)]
        raw+=(desired-raw.max(1))[:,None]
        return raw
    v,u=direction(P);z=raw@v;y=raw-z[:,None]*u
    c,width=conditional_parameters(P,y,u,.0001)
    # Remove the Stage 5 proposal floor; deliberately much narrower.
    width=np.sqrt(np.maximum(width*width-FLOOR**2,1e-12))
    return y+(c+width*z)[:,None]*u
