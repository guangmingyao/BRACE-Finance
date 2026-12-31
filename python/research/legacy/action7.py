"""Task-aware rational action compression; final recovery remains space-time."""
import numpy as np
from paper1_core import svd_basis
from enrich6 import repeated,compress,SHIFTS

GRID7=tuple(np.geomspace(1.,2048.,10))
def transforms(V,L,w,h,Vsel,Lsel,hsel,cap=18):
    B,d6=repeated(V,L,w,h,Vsel,Lsel,hsel,SHIFTS,3)
    W,d7=repeated(V,L,w,h,Vsel,Lsel,hsel,GRID7,4)
    return {
        'actions18':compress(V,L,w,cap,B),
        'dense_equilibrated':compress(V,L,w,cap,W),
        # Every rational action already uses the same payoff norm.
        'dense_POD':W@svd_basis(V@W,L@W,w,cap,.03,1e-10,normalize=False),
    },d6,d7
