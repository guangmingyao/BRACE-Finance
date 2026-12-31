"""Independent replay of every Stage17 stored fit and all serial controls.
No reference values used for generating coefficients. No inherited write."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import json,hashlib,csv
import numpy as np
from models import Model,states
from run_stage13 import grids,make_lift,project_metrics
from run_stage17 import variants,graded_mesh
from verify_results11 import raw
from audit_trajectory10 import eval_trajectory
from paper1_core import time_basis
from sampling5 import sample
from run_stage6 import TALL,evaluate,rms
from bounds9 import metrics

def main():
    root=Path('stage17_results');stats={'inherited':0,'trials':0,'fits':0,'direct_and_brace_controls':0,'max_replay':0.,'max_continuity':0.,'max_maturity':0.,'max_pythagorean_defect':0.,'max_old_prediction_difference':0.}
    for name,digest in json.loads(Path('stage16_manifest.json').read_text())['files'].items():
        with open(name,'rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==digest,name
        stats['inherited']+=1
    for file in sorted((root/'records').glob('*.csv')):
        group,case,ds,ss=file.stem.split('_');d=int(ds[1:]);seed=int(ss);P=Model(case,d)
        old=Path('stage15_results')/group/f'{case}_{ds}_{ss}';ref=old.with_name(old.name+'_reference.npz')
        if not ref.exists():ref=Path('stage14_results')/('regression' if group=='regression' else 'main')/ref.name
        R=list(csv.DictReader(file.open()));stats['trials']+=1
        assert len(R)==len(variants(P)); ta=np.unique(np.r_[10.**np.linspace(-5.3,-.03,24),np.linspace(.017,.993,24)])
        with np.load(file.with_name(file.stem+'_fit.npz')) as fits,np.load(file.with_name(file.stem+'_pred.npz')) as preds,np.load(ref) as refp,np.load(old.with_name(old.name+'_pred.npz')) as oldp:
            ix=fits['assets'];xx=grids(P,seed);data={}
            for law,x in xx.items():
                np.testing.assert_array_equal(x,preds['x_'+law]);np.testing.assert_array_equal(x,oldp['x_'+law])
                V,L=raw(P,x,ix);ell,rr=make_lift(P,x).fields(TALL);data[law]=(V,L,ell,rr)
            audits={}
            for law,x in [('ordinary',states(P.d,64,seed+1760000)),('transported',sample(P,64,seed+1770000,'transport')[0])]:
                V,L=raw(P,x,ix);audits[law]=(V,L,make_lift(P,x).fields(ta)[1])
            for r in R:
                m=r['variant'];stats['fits']+=1
                C=fits[(m if m.startswith('cap') else 'baseline')+'_C'];tr=fits[m+'_trace'];co=fits[m+'_coefficients'];mesh=fits[m+'_mesh']
                np.testing.assert_array_equal(mesh,graded_mesh(int(r['slabs'])))
                assert C.shape[1]==int(r['rank']) and co.shape==(int(r['slabs']),int(r['rank']),int(r['degree']))
                assert np.isfinite(C).all() and np.isfinite(co).all()
                if not m.startswith('cap'):np.testing.assert_array_equal(C,fits['baseline_C'])
                cont=np.max(np.abs(tr[1:]-(tr[:-1]+co[:-1]@time_basis(np.array([1.]),co.shape[-1])[0][0])),initial=0.)
                stats['max_continuity']=max(stats['max_continuity'],cont);assert cont<1e-10 and np.max(abs(tr[0]))==0
                z,dz=eval_trajectory(mesh,tr,co,TALL);zz,dd=eval_trajectory(mesh,tr,co,ta)
                for law,(V,L,ell,rr) in data.items():
                    phi=V@C;y=ell+phi@z;Rr=phi@dz+(L@C)@z+rr
                    delta=np.max(abs(y-preds[law+'__'+m]));stats['max_replay']=max(stats['max_replay'],delta)
                    np.testing.assert_allclose(y,preds[law+'__'+m],atol=2e-10,rtol=2e-10)
                    e=np.max(abs(y[:,0]-P.payoff(xx[law])));stats['max_maturity']=max(stats['max_maturity'],e);assert e<1e-10
                    q=project_metrics(refp[law+'_Y'],refp[law+'_U'],y,ell,phi,Rr);q.update(metrics(P,xx[law],TALL,y))
                    stats['max_pythagorean_defect']=max(stats['max_pythagorean_defect'],q['pythagorean_defect'])
                    for k,v in q.items():np.testing.assert_allclose(v,float(r[k if law=='fixed' else 'narrow_'+k]),atol=2e-10,rtol=2e-7)
                    if m in ('baseline','transport1024'):
                        oldkey=law+'__fixed_'+('full' if m=='baseline' else 'transport')
                        stats['max_old_prediction_difference']=max(stats['max_old_prediction_difference'],np.max(abs(y-oldp[oldkey])))
                        np.testing.assert_allclose(y,oldp[oldkey],atol=2e-7,rtol=2e-6)
                for law,(V,L,rr) in audits.items():
                    v=rms((V@C)@dd+(L@C)@zz+rr)
                    np.testing.assert_allclose(v,float(r[law+'_probe_residual']),atol=2e-10,rtol=2e-7)
    for file in sorted((root/'competition').glob('*.csv')):
        case,ds,ss=file.stem.split('_');group='primary' if case=='F4' else 'confirmation'
        ref=Path('stage15_results')/group/(file.stem+'_reference.npz')
        if not ref.exists():ref=Path('stage14_results/main')/ref.name
        with np.load(ref) as f,np.load(file.with_name(file.stem+'_pred.npz')) as p:
            for row in csv.DictReader(file.open()):
                stats['direct_and_brace_controls']+=1
                for k,v in evaluate(f['fixed_Y'],f['fixed_U'],p[row['method']]).items():np.testing.assert_allclose(v,float(row[k]),atol=2e-10,rtol=2e-7)
    assert stats['fits']==144 and stats['trials']==12 and stats['direct_and_brace_controls']==63,stats
    stats={k:float(v) if isinstance(v,np.floating) else v for k,v in stats.items()}
    (root/'verification.json').write_text(json.dumps(stats,indent=2));print(json.dumps(stats,indent=2))
if __name__=='__main__':main()
