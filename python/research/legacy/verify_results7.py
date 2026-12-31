"""Check frozen price and Greek arrays and every reported RMS, including
refined references. Does not rerun expensive training or reference integration."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import csv
from pathlib import Path
import numpy as np
from models import states,TIMES,Model
from numpy.testing import assert_allclose,assert_array_equal

def read(p):
 with p.open() as f:return list(csv.DictReader(f))
def main():
 root=Path('stage7_results');N=0;G=0;worst=0.;groups=set()
 for path in sorted(root.glob('*/records.csv')):
  if path.parent.name=='audit100':continue
  rows=read(path);by={}
  for r in rows:by.setdefault((r['case'],int(r['d']),r['correlation'],int(r['seed'])),[]).append(r)
  for (c,d,k,s),rr in by.items():
   fn=path.parent/f'{c}_d{d}_{k}_{s}.npz'
   with np.load(fn) as f:
    t=f['t'];y=f['Y'];u=f['U'];x=f['x'];j=np.searchsorted(t,TIMES[1:])
    assert_array_equal(x,states(d,len(x),s+100000))
    assert_allclose(y[:,0],Model(c,d,k).payoff(x),atol=1e-14)
    assert np.isfinite(y).all() and np.isfinite(u).all() and (u>=0).all()
    for r in rr:
     v=f[r['method']];assert v.shape==y.shape and np.isfinite(v).all()
     e=np.linalg.norm(v[:,j]-y[:,j])/np.linalg.norm(y[:,j])
     assert_allclose(e,float(r['relative_rms']),rtol=1e-8,atol=1e-13)
     if r.get('pythagorean_defect'):worst=max(worst,float(r['pythagorean_defect']))
     assert float(r['total_seconds'])>=0
     N+=1
    groups.add((c,d,k,s))
  print(path.parent.name, len(rows),'price rows verified')
 for path in sorted(root.glob('*/greeks.csv')):
  rows=read(path);by={}
  for r in rows:by.setdefault((r['case'],int(r['d']),r['correlation'],int(r['seed'])),[]).append(r)
  for (c,d,k,s),rr in by.items():
   with np.load(path.parent/f'greeks_{c}_d{d}_{k}_{s}.npz') as f:
    for r in rr:
     i=int(r['asset']);j=np.flatnonzero(np.isclose(f['t'],float(r['tau']),rtol=0,atol=1e-14))[0]
     y=f[f'Y_a{i}'][:,j];v=f[f"{r['method']}_a{i}"][:,j]
     assert np.isfinite(v).all() and np.isfinite(y).all()
     e=np.linalg.norm(v-y,axis=0)/np.maximum(np.linalg.norm(y,axis=0),1e-300)
     assert_allclose(e,[float(r['delta_relative_rms']),float(r['gamma_relative_rms'])],atol=1e-12,rtol=1e-9)
     G+=1
  print(path.parent.name,len(rows),'Greek rows verified')
 for r in read(root/'audit100/records.csv'):
  with np.load(root/'audit100'/f"F5_d100_equicorrelation_{r['seed']}.npz") as f:
   assert_allclose(np.linalg.norm(f[r['method']]-f['Y'])/np.linalg.norm(f['Y']),float(r['fine_error']),atol=1e-13)
 # Exact Stage 6 working-bank reconstruction on the original price grid.
 for s in (42,142,242):
  with np.load(f'stage6_results/main/F5_d8_{s}.npz') as a,np.load(root/'f5_8'/f'F5_d8_equicorrelation_{s}.npz') as b:
   assert_array_equal(a['x'],b['x']);assert_array_equal(a['Y'],b['Y'])
   assert_allclose(a['shifted_only'],b['actions18'],rtol=1e-6,atol=1e-9)
 assert {x[0] for x in groups}==set(('F1','F2','F3','F4','F5'))
 assert worst<1e-4,worst
 print('Verified',N,'price rows,',G,'Greek rows;',len(groups),'distinct benchmark/dimension/correlation/seed combinations.')
 print('Max numerical Pythagorean defect:',worst)
if __name__=='__main__':main()
