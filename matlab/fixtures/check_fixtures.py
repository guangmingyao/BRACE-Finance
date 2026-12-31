"""Read-only Python checks of archive files; NOT execution of MATLAB."""
from pathlib import Path
from scipy.io import loadmat
import numpy as np
root=Path(__file__).resolve().parent
for p in sorted(root.glob('*D.mat')):
 a=loadmat(p);x=a['x'];d=x.shape[1]
 assert all(np.all(np.isfinite(v)) for k,v in a.items() if not k.startswith('_'))
 assert a['V'].shape==a['L'].shape and a['C'].shape==(d,d)
 assert np.min(np.linalg.eigvalsh(a['C']))>0
 expected={'F1':56,'F2':70,'F3':160 if d<=8 else 152,'F4':142 if d<=8 else 134,'F5':82}[p.name[:2]]
 assert a['V'].shape[1]==expected
 print('PASS archive',p.name, 'bank',a['V'].shape)
a=loadmat(root/'F1_recovery.mat');z=a['trace'];co=a['coeff'];p=co.shape[1]
end=1-(-1.)**np.arange(1,p+1)
assert np.max(np.abs(z[:,1:]-z[:,:-1]-np.einsum('rkj,k->rj',co[:,:,:-1],end)))<1e-10
assert np.max(np.abs(z[:,0]))==0
X=np.vstack([a['V'],.03*a['L']])/np.sqrt(len(a['V']))
print('PASS archived exact trace/continuity; graph defect',np.linalg.norm(X.T@X-np.eye(X.shape[1]),2))
for k in ('march','globalPrice'):
 err=np.linalg.norm(a[k][:,1:]-a['reference'][:,1:])/np.linalg.norm(a['reference'][:,1:])
 print(k,'archived relative RMS',err)
 assert err<1e-3
