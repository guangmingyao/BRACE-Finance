"""Independent reconstruction of archived Stage15 predictions, maturity,
continuity, error decomposition, omission masks, and comparison grids."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import csv,json
from pathlib import Path
import numpy as np
from numpy.testing import assert_allclose,assert_array_equal
from models import Model
from run_stage13 import grids,lift_values,make_lift,project_metrics
from run_stage15 import raw_labels,CONFIG,PROTOCOL
from verify_results11 import raw
from audit_trajectory10 import eval_trajectory
from paper1_core import time_basis
from bounds9 import metrics
from run_stage6 import TALL,evaluate

def main():
    root=Path('stage15_results');stats={'trials':0,'fits':0,'direct':0,'max_price_reconstruction':0.,'max_continuity_defect':0.,'max_maturity_defect':0.,'max_projection_identity_abs':0.,'baseline_replay_max':0.}
    for group in ('primary','regression','confirmation'):
        for k in PROTOCOL[group]['cases']:
            c,d=k.split(':');P=Model(c,int(d))
            for seed in PROTOCOL[group]['seeds']:
                stem=f'{c}_d{d}_{seed}';folder=root/group
                with np.load(folder/(stem+'_fit.npz')) as f,np.load(folder/(stem+'_pred.npz')) as p:
                    assert_array_equal(p['t'],TALL);mesh=f['mesh'];ix=f['assets'];xx=grids(P,seed)
                    assert len(mesh)==61
                    for law,x in xx.items():assert_array_equal(p['x_'+law],x)
                    if group=='confirmation':
                        rfile=folder/(stem+'_reference.npz')
                    else:
                        rfile=Path('stage14_results')/('main' if group=='primary' else 'regression')/(stem+'_reference.npz')
                    with np.load(rfile) as rf:
                        assert_array_equal(rf['t'],TALL);ref={k:(rf[k+'_Y'],rf[k+'_U']) for k in xx}
                    data={}
                    for law,x in xx.items():
                        V,L=raw(P,x,ix);ell=lift_values(P,x,TALL);R=make_lift(P,x).fields(TALL)[1];data[law]=(V,L,ell,R)
                    rows=list(csv.DictReader((folder/(stem+'_records.csv')).open()));stats['trials']+=1
                    assert len(rows)==len(PROTOCOL[group+'_methods'])-(int('fixed_no5' in PROTOCOL[group+'_methods'] and c not in ('F3','F5')))
                    labels=raw_labels(P,xx['fixed']);k5=[i for i,l in enumerate(labels) if l.startswith('cumulant5(')]
                    for row in rows:
                        m=row['method'];C=f[m+'_C'];a=f[m+'_trace'];co=f[m+'_coefficients'];stats['fits']+=1
                        assert C.shape[1]==int(row['rank']);assert co.shape==(60,C.shape[1],6)
                        assert np.isfinite(C).all() and np.isfinite(co).all();assert_allclose(a[0],0.,atol=1e-13)
                        cont=a[1:]-(a[:-1]+co[:-1]@time_basis(np.array([1.]),6)[0][0])
                        stats['max_continuity_defect']=max(stats['max_continuity_defect'],np.max(abs(cont)))
                        assert_allclose(cont,0.,atol=1e-10)
                        if m=='fixed_no5':assert k5;assert_allclose(C[k5],0,atol=0)
                        if m in ('fixed_noanchors','fixed_lean'):assert_allclose(C[-2*len(ix):],0,atol=0)
                        if m.endswith('_transport'):
                            base=m.removesuffix('_transport')+'_full'
                            assert_array_equal(C,f[base+'_C']);assert_array_equal(f['transport_x'][:768],f['fixed_x'][:768]);assert len(f['transport_x'])==1024
                        z,dz=eval_trajectory(mesh,a,co,TALL)
                        for law,x in xx.items():
                            V,L,ell,R=data[law];phi=V@C;y=ell+phi@z
                            err=float(np.max(abs(y-p[law+'__'+m])));stats['max_price_reconstruction']=max(stats['max_price_reconstruction'],err)
                            assert_allclose(y,p[law+'__'+m],rtol=2e-10,atol=2e-10)
                            mat=float(np.max(abs(y[:,0]-P.payoff(x))));stats['max_maturity_defect']=max(stats['max_maturity_defect'],mat)
                            assert mat<1e-10
                            pr=project_metrics(*ref[law],y,ell,phi,phi@dz+(L@C)@z+R);pr.update(metrics(P,x,TALL,y))
                            stats['max_projection_identity_abs']=max(stats['max_projection_identity_abs'],pr['pythagorean_defect'])
                            for key,val in pr.items():
                                col=key if law=='fixed' else 'narrow_'+key
                                assert_allclose(float(row[col]),val,atol=2e-10,rtol=2e-7,err_msg=f'{stem} {m} {col}')
                            if m=='fixed_full' and group!='confirmation':
                                with np.load(rfile.with_name(stem+'_pred.npz')) as pp:
                                    err=float(np.max(abs(y-pp[law+'__fixed_free'])))
                                    assert_allclose(y,pp[law+'__fixed_free'],rtol=2e-6,atol=2e-7)
                                    stats['baseline_replay_max']=max(stats['baseline_replay_max'],err)
                    if group=='confirmation':
                        for r in csv.DictReader((folder/(stem+'_direct.csv')).open()):
                            stats['direct']+=1
                            for key,val in evaluate(*ref['fixed'],p['fixed__'+r['method']]).items():
                                assert_allclose(float(r[key]),val,rtol=2e-7,atol=2e-10)
    stats={k:float(v) if isinstance(v,np.floating) else v for k,v in stats.items()}
    (root/'verification.json').write_text(json.dumps(stats,indent=2));print(json.dumps(stats,indent=2))
if __name__=='__main__':main()
