"""Independently recompute the stored Stage 10 metrics, projection geometry,
blend choices, exact archived reference alignment, and matched-cost frontiers.
The continuous audit additionally recomputes actual guard margins separately.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import numpy as np
from numpy.testing import assert_allclose
from models import Model,TIMES
from blend10 import read,load,raw_values,weight,PRICE,SHAPE,BLEND
from shape10 import shape_metrics
from bounds9 import metrics
from run_stage6 import evaluate,TALL,rms
from cost10 import frontier
ROOT=Path('stage10_results')
GROUPS=['f5','f4','regression','scale_50','scale_100','blend','isolated_fit','continuous_audit']
def check(x,y,k):
    assert_allclose(float(x),float(y),rtol=2e-10,atol=3e-13,err_msg=k)
def main():
    n=ng=ns=nsl=npj=0;cases=set()
    for group in GROUPS:
        d=ROOT/group;rows=read(d/'records.csv');keys=set()
        for a in rows:
            c,k,s,m=a['case'],int(a['d']),a['seed'],a['method'];P=Model(c,k);stem=f'{c}_d{k}_{s}';cases.add(c)
            f=load(d/(stem+'.npz'));sh=load(d/('shape_'+stem+'.npz'));co=load(d/('coeff_'+stem+'.npz'))
            x,t,Y,U,p=(f[z] for z in ['x','t','Y','U',m]);assert np.array_equal(t,TALL);assert np.isfinite(p).all()
            assert_allclose(Y[:,0],P.payoff(x),atol=1e-13);assert_allclose(p[:,0],P.payoff(x),atol=1e-13)
            dd,gg=sh[m+'_delta'],sh[m+'_gamma'];assert np.isfinite(dd).all() and np.isfinite(gg).all()
            for q,v in dict(evaluate(Y,U,p),**metrics(P,x,t,p),**shape_metrics(P,x,t,sh['assets'],dd,gg)).items():check(v,a[q],group+'/'+m+'/'+q)
            near=(t>0)&(t<=.01);check(rms(p[:,near]-Y[:,near]),a['near_absolute_rms'],'near absolute')
            key=(c,k,s)
            if key not in keys:keys.add(key);V=raw_values(P,x,co['assets'])
            # records are always grouped by exact case/d/seed, cache last bank
            phi=V@co[m+'_C'];assert_allclose(phi@co[m+'_Z']+f['ell'],p,atol=2e-12)
            j=np.searchsorted(t,TIMES[1:]);Q,sig,_=np.linalg.svd(phi,full_matrices=False);Q=Q[:,sig>sig[0]*1e-11]
            proj=Q@(Q.T@(Y[:,j]-f['ell'][:,j]));den=rms(Y[:,j]);pe=rms(proj+f['ell'][:,j]-Y[:,j])/den;gap=rms(p[:,j]-f['ell'][:,j]-proj)/den
            check(pe,a['projection_rms'],'projection');check(gap,a['recovery_gap'],'recovery gap')
            e=float(a['relative_rms']);assert abs(e*e-pe*pe-gap*gap)/max(e*e,1e-300)<1e-6
            if a.get('fine_audit_rms'):
                fine=load(Path('stage7_results/audit100')/f'F5_d{k}_equicorrelation_{a["seed"]}.npz')
                assert np.array_equal(x,fine['x']);j=np.searchsorted(t,fine['t']);check(rms(p[:,j]-fine['Y'])/rms(fine['Y']),a['fine_audit_rms'],'fine')
            if group=='blend':
                original=ROOT/a['group'];b=load(original/(stem+'.npz'));ss=load(original/('shape_'+stem+'.npz'))
                orig=[r for r in read(original/'records.csv') if r['case']==c and r['d']==str(k) and r['seed']==a['seed']]
                rp,rs=[float(next(r['independent_residual_score'] for r in orig if r['method']==z)) for z in (PRICE,SHAPE)]
                w=weight(rp,rs);check(w,a['weight'],'blind selection weight');ub=(1-w)*rp+w*rs;check(ub,a['independent_residual_upper_bound'],'residual cap')
                assert ub<=1.100000000001*rp
                assert_allclose(p,(1-w)*b[PRICE]+w*b[SHAPE],atol=1e-13)
                for v,z in [(dd,'_delta'),(gg,'_gamma')]:assert_allclose(v,(1-w)*ss[PRICE+z]+w*ss[SHAPE+z],atol=1e-13)
            n+=1;npj+=1
        for filename in ('greeks','stress'):
            path=d/(filename+'.csv')
            if not path.exists():continue
            for a in read(path):
                stem=f"{a['case']}_d{a['d']}_{a['seed']}";m=a['method']
                if filename=='stress':
                    f=load(d/f'stress_{stem}.npz')
                    for k,v in evaluate(f['Y'],f['U'],f[m]).items():check(v,a[k],'stress')
                    ns+=1
                else:
                    f=load(d/f"greeks_{a['grid']}_{stem}.npz");i=a['asset'];j=np.searchsorted(f['t'],float(a['tau']));y=f['Y_a'+i][:,j];u=f['U_a'+i][:,j];p=f[m+'_a'+i][:,j]
                    for k,q in enumerate(('delta','gamma')):
                        den=rms(y[:,k]);ab=rms(p[:,k]-y[:,k]);un=rms(u[:,k])
                        check(ab,a[q+'_absolute_rms'],'Greek abs');check(ab/max(den,1e-300),a[q+'_relative_rms'],'Greek rel');check(un/max(den,1e-300),a[q+'_reference_uncertainty'],'Greek uncertainty')
                    ng+=1
        if (d/'slabs.csv').exists():
            log=read(d/'slabs.csv')
            for a in rows:
                if a['method'] not in (PRICE,'shape_coarse',SHAPE):continue
                b=[r for r in log if all(r[k]==a[k] for k in ('case','d','seed','method'))];assert len(b)==60
                for i in (0,1,2,3):
                    for r in b:
                        for tag in ('enforced_fraction','audit_fraction','bernstein_poly_fraction','bernstein_screen_fraction'):
                            assert 0<=float(r[f'{tag}_{i}'])<=1
                        assert float(r[f'bernstein_screen_fraction_{i}'])<=float(r[f'bernstein_poly_fraction_{i}'])+1e-12
                for tag in ('enforced','audit'):
                    pref='guard' if tag=='enforced' else 'audit'
                    check(max(float(r[f'{tag}_max_0']) for r in b),a[pref+'_max_price'],'slab price')
                    check(max(float(r[f'{tag}_max_{k}']) for r in b for k in (1,2,3)),a[pref+'_max_shape'],'slab shape')
                assert int(a['price_infeasible_slabs'])==sum(float(r['enforced_max_0'])>1e-7 for r in b)==0
                assert int(a['shape_infeasible_slabs'])==sum(max(float(r[f'enforced_max_{k}']) for k in (1,2,3))>1e-7 for r in b)
                nsl+=len(b)
    assert cases=={'F1','F2','F3','F4','F5'}
    cost=read(ROOT/'cost'/'records.csv');assert len(cost)==42
    for a in cost:
        f=load(ROOT/'cost'/f"F5_d8_{a['seed']}.npz")
        for k,v in evaluate(f['Y'],f['U'],f[a['method']]).items():check(v,a[k],'cost matched price')
        import json
        check(np.median(json.loads(a['repeat_seconds'])),a['online_seconds'],'median repeat')
        check(float(a['online_seconds'])+float(a['offline_seconds']),a['total_seconds'],'total')
    # Regenerate exact recorded frontiers with numerical cost fields.
    clean=[dict(a,seed=int(a['seed']),total_seconds=float(a['total_seconds']),online_seconds=float(a['online_seconds'])) for a in cost]
    ff=frontier(clean);logged=read(ROOT/'cost'/'frontier.csv');assert len(ff)==len(logged)
    for a,b in zip(ff,logged):
        for k in ('seed','family','cost_metric','observed_feasible','method'):assert str(a[k])==b[k]
        if a['method']:check(a['seconds'],b['seconds'],'frontier cost');check(a['relative_rms'],b['relative_rms'],'frontier RMS')
    print(f'Verified {n} price/shape records, {ng} Greek rows, {ns} stress-price rows, {npj} projection identities, {nsl} slab log entries, {len(cost)} cost records and {len(ff)} threshold/cost frontiers.')
if __name__=='__main__':main()
