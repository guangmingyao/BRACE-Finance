"""Independent replay of all new coefficients/price records, plus deterministic
solution-slice audit and table generation. No solver fitting is performed."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,csv,json,sys,re
from pathlib import Path
from collections import defaultdict
import numpy as np
root=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--base',required=True,type=Path);p.add_argument('--skip-slices',action='store_true');a=p.parse_args()
base=a.base.resolve();sys.path.insert(0,str(base));os.chdir(base)
from models import Model,states,TIMES
from run_stage13 import grids,make_lift,project_metrics,lift_values
from run_stage17 import graded_mesh
from verify_results11 import raw
from run_stage18 import training,source,quad_resid
from run_stage6 import TALL,rms
from audit_trajectory10 import eval_trajectory
from paper1_core import time_basis
from bounds9 import metrics
from references import geometric_call
from collective7 import conditional_collective
from max8 import maximum_local_quadrature
from scipy.special import roots_legendre
from scipy import linalg
pdir=root/'stage20_paper';out=root/'stage20_results';proto=json.loads((root/'protocol20.json').read_text())
q,wt=roots_legendre(14);q=(q+1)/2;wt=wt/2;mesh=graded_mesh(60);tt=(mesh[:-1,None]+np.diff(mesh)[:,None]*q).ravel()
report=dict(trials=0,fits=0,objective_pairs=0,exact_maturity_max=0.,continuity_max=0.,price_replay_max=0.,reference_subset_checks=0,slices_checked=0,max_pythagorean_defect=0.)
groups=defaultdict(list);allrows=[]
def eq(x,y):np.testing.assert_allclose(x,y,rtol=3e-7,atol=2e-10)
for c,d in proto['cases']:
 P=Model(c,d)
 for seed in proto['seeds']:
  stem=f'{c}_d{d}_{seed}';fpath=out/'records'/stem
  rs=list(csv.DictReader(open(fpath.with_name(stem+'_records.csv'))))
  assert [r['method'] for r in rs]==['march60','global60']
  with np.load(fpath.with_name(stem+'_fit.npz')) as f,np.load(fpath.with_name(stem+'_pred.npz')) as pred,np.load(fpath.with_name(stem+'_reference.npz')) as ref:
   C,ix=f['C'],f['assets'];train=training(P,seed);V,L=raw(P,train,ix);force=source(P,train,seed)(tt);design=grids(P,seed);fields={}
   for law,x in design.items():
    np.testing.assert_array_equal(x,pred['x_'+law]);v,l=raw(P,x,ix);ell,R=make_lift(P,x).fields(TALL);fields[law]=(v@C,l@C,ell,R)
    if c in ['F1','F2']:
     y=np.column_stack([geometric_call(P,x,t) for t in TALL]);eq(y,ref[law+'_Y']);eq(0,ref[law+'_U'])
    else:
     k=int(np.where(TALL==.25)[0][0]);y,u=conditional_collective(P,x[:4],.25,2**(16 if d==100 else 15),8,seed+1880000)
     eq(y,ref[law+'_Y'][:4,k]);eq(u,ref[law+'_U'][:4,k]);report['reference_subset_checks']+=1
   for r in rs:
    name=r['method'];tr,co=f[name+'_trace'],f[name+'_coefficients']
    cont=np.max(abs(tr[1:]-(tr[:-1]+co[:-1]@time_basis(np.array([1.]),6)[0][0])))
    assert cont<1e-9 and np.max(abs(tr[0]))==0.;eq(cont,float(r['continuity']));report['continuity_max']=max(report['continuity_max'],float(cont))
    z,dz=eval_trajectory(mesh,tr,co,TALL)
    for law,x in design.items():
     v,l,ell,R=fields[law];y=ell+v@z;eq(y,pred[law+'__'+name]);report['price_replay_max']=max(report['price_replay_max'],float(np.max(abs(y-pred[law+'__'+name]))))
     initial=float(np.max(abs(y[:,0]-P.payoff(x))));assert initial<1e-12;report['exact_maturity_max']=max(report['exact_maturity_max'],initial)
     metrics0=project_metrics(ref[law+'_Y'],ref[law+'_U'],y,ell,v,v@dz+l@z+R);metrics0.update(metrics(P,x,TALL,y))
     for key,val in metrics0.items():eq(val,float(r[('narrow_' if law=='narrow' else '')+key]))
     report['max_pythagorean_defect']=max(report['max_pythagorean_defect'],float(metrics0['pythagorean_defect']))
    eq(quad_resid(V@C,L@C,mesh,q,wt,tr,co,force),float(r['sampled_residual']))
    assert int(r['rank'])==C.shape[1]
    groups[c,d,name].append(r);allrows.append(r);report['fits']+=1
   assert float(rs[1]['sampled_residual'])<=float(rs[0]['sampled_residual'])*(1+1e-8)
   eq(float(rs[1]['projection_rms']),float(rs[0]['projection_rms']))
   report['objective_pairs']+=1;report['trials']+=1
  print('verified',stem,flush=True)
assert report['trials']==15 and report['fits']==30
if not a.skip_slices:
 for c,d in [('F1',1),('F2',8),('F3',8),('F5',8),('F4',8)]:
  P=Model(c,d);path=out/'visualization'/f'{c}_slice.npz'
  with np.load(path) as f,np.load(base/'stage18_results'/'records'/f'{c}_d{d}_1871_fit.npz') as saved:
   if c=='F1':x=np.log(f['spot'][:,None]);t=f['time'];pred=f['brace'];check=np.column_stack([geometric_call(P,x,u) for u in t]);eq(check,f['reference'])
   else:x=f['x'];t=np.array([float(f['tau'])]);pred=f['brace'][:,None];eq(f['payoff'],P.payoff(x))
   z,_=eval_trajectory(mesh,saved['march60_trace'],saved['march60_coefficients'],t)
   ix=np.arange(0,len(x),max(1,len(x)//12));xx=x[ix]
   v,_=raw(P,xx,saved['assets']);eq(lift_values(P,xx,t)+(v@saved['C'])@z,pred[ix])
   if c=='F2':eq(geometric_call(P,x,t[0]),f['reference'])
   if c in ['F3','F5']:
    y,e=conditional_collective(P,xx,t[0],2**14,8,406001);eq(y,f['reference'][ix]);eq(e,f['reference_uncertainty'][ix])
   if c=='F4':
    y=maximum_local_quadrature(P,xx,t[0],32,96);eq(y,f['reference'][ix])
   report['slices_checked']+=1
def tex(x):
 if x==0:return '$0$'
 v,e=f'{x:.2e}'.split('e');return '$'+v+r'\times10^{'+str(int(e))+'}$'
keys=['relative_rms','projection_rms','recovery_gap','narrow_relative_rms','reference_uncertainty']
def stats(rs,k):return np.median([float(r[k]) for r in rs])
rows=[]
for (c,d,m),rs in sorted(groups.items()):
 row={'case':c,'d':d,'method':m,'n':len(rs),'rank':int(stats(rs,'rank'))}
 for k in keys:row[k+'_median']=float(stats(rs,k));row[k+'_max']=float(max(float(r[k]) for r in rs))
 rows.append(row)
for f,v in [(out/'new_summary.csv',rows),(out/'all_new_records.csv',allrows)]:
 with f.open('w',newline='') as fd:
  w=csv.DictWriter(fd,fieldnames=list(v[0]));w.writeheader();w.writerows(v)
with (pdir/'tables'/'balanced20.tex').open('w') as f:
 f.write('% Generated from independent Stage 20 validation records.\n')
 for r in rows:
  if r['method']!='march60':continue
  f.write(' & '.join([r['case']+', '+str(r['d'])+'D',str(r['rank']),tex(r['relative_rms_median']),tex(r['relative_rms_max']),tex(r['projection_rms_median']),tex(r['recovery_gap_median']),tex(r['narrow_relative_rms_median']),tex(r['reference_uncertainty_median'])])+r' \\'+'\n')
with (pdir/'tables'/'new_seeds20.tex').open('w') as f:
 for c,d in proto['cases']:
  m=sorted(groups[c,d,'march60'],key=lambda r:int(r['seed']));g=sorted(groups[c,d,'global60'],key=lambda r:int(r['seed']))
  for r,h in zip(m,g):
   f.write(' & '.join([c+', '+str(d)+'D',r['seed'],tex(float(r['relative_rms'])),tex(float(h['relative_rms'])),tex(float(r['projection_rms'])),tex(float(r['reference_uncertainty']))])+r' \\'+'\n')
(out/'verification20.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
