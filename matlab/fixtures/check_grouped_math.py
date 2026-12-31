"""Independent Python check of the compressed slot grouping used by the port.
Uses the existing Python graph coefficients to verify symmetric monomial
compression and analytic contractions for signed and positive baskets.
This does NOT run MATLAB.
"""
import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
from collections import Counter
from math import factorial
from pathlib import Path
sys.path.insert(0,str(Path(sys.argv[1]).resolve()/'research/legacy'))
from models import Model,states
from grouped7 import grouping,tensor,partitions,grouped_jets
for case,d in [('F3',500),('F5',100)]:
 P=Model(case,d);x=states(d,4,9044)
 a,v,pairs,grp=grouping(P);G=len(pairs);ind=np.eye(G)[grp]
 for s in (.001,.25,1.):
  y=np.exp(x+s*(P.r-P.div))*(P.w if case=='F3' else P.signed_w)
  pows={j:y**j for j in range(1,11)}
  W={j:pows[j]@ind for j in range(1,11)}
  A={j:(pows[j]*(j*P.b+.5*j*j*P.vol**2))@ind for j in range(1,6)}
  common={j:j*W[j]*pairs[:,0] for j in range(1,6)}
  truth=grouped_jets(P,x,s)
  for k in range(1,6):
   value=np.zeros(len(x));act=value.copy();grad=np.zeros_like(x)
   for part in partitions(k):
    T=tensor(s,tuple(pairs[:,0]),tuple(pairs[:,1]),part)
    m=len(part);g=np.indices((G,)*m).reshape(m,-1).T
    mask=np.ones(len(g),bool)
    for j in range(1,m):
     if part[j]==part[j-1]:mask &= g[:,j]>=g[:,j-1]
    g=g[mask];c=T[tuple(g.T)].copy()
    for key,cnt in Counter(part).items():
     if cnt<2:continue
     perm=np.full(len(g),float(factorial(cnt)))
     for j in range(G):
      perm/=np.array([factorial(int(z)) for z in np.sum(g[:,np.array(part)==key]==j,axis=1)])
     c*=perm
    f=[W[j][:,g[:,i]] for i,j in enumerate(part)]
    def product(skip):
     return np.prod([z for j,z in enumerate(f) if j not in skip],axis=0) if len(skip)<m else np.ones((len(x),len(g)))
    value+=product([])@c
    for i,j in enumerate(part):
     b=product([i])*c
     df=b@np.eye(G)[g[:,i]]
     grad+=df[:,grp]*j*pows[j]
     act+=np.sum(df*A[j],axis=1)
     for l,k0 in enumerate(part[i+1:],i+1):
      cov=common[j][:,g[:,i]]*common[k0][:,g[:,l]]
      same=g[:,i]==g[:,l]
      cov[:,same]+=j*k0*W[j+k0][:,g[same,i]]*pairs[g[same,i],1]
      act+=np.sum(product([i,l])*c*cov,axis=1)
   for actual,expected in ((value,truth[k].v),(grad,truth[k].g),(act,truth[k].a)):
    np.testing.assert_allclose(actual,expected,rtol=1e-8,atol=1e-12)
 print('PASS grouped compressed monomials and operator contracts',('F4' if case=='F5' else case),d)
