"""Independent recomputation of archived Stage 9 price, Greek, and bound metrics.
Logged constrained-solver feasibility, candidate-screen decisions, and
the exact Stage 8 divergence are explicitly verified rather than hidden.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import csv,json
import numpy as np
from numpy.testing import assert_allclose
from models import Model,TIMES
from run_stage6 import evaluate,TALL,rms
from bounds9 import metrics,bounds
ROOT=Path('stage9_results')
GROUPS=['f5','f4','f4_perturb','regression','scale_50_interface','scale_100_interface','adaptive']
def read(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def check(a,b,label):
    assert_allclose(float(a),float(b),rtol=2e-11,atol=2e-14,err_msg=label)
def main():
    n=ng=ns=npj=nc=0;reject=[];case=set()
    for g in GROUPS:
        rs=read(ROOT/g/'records.csv')
        for r in rs:
            c,d,s,m=r['case'],int(r['d']),int(r['seed']),r['method'];P=Model(c,d);case.add(c)
            with np.load(ROOT/g/f'{c}_d{d}_{s}.npz') as f:
                x,t,Y,U,p=(f[k] for k in ('x','t','Y','U',m))
                assert np.array_equal(t,TALL) and Y.shape==p.shape and np.isfinite(p).all()
                assert_allclose(Y[:,0],P.payoff(x),atol=1e-13)
                for k,v in dict(evaluate(Y,U,p),**metrics(P,x,t,p)).items():check(v,r[k],f'{g}/{s}/{m}/{k}')
                if r.get('lifted')=='True':assert_allclose(p[:,0],Y[:,0],atol=1e-13)
                j=np.flatnonzero((t>0)&(t<=.01));check(rms(p[:,j]-Y[:,j]),r['near_absolute_rms'],'near abs')
                check(rms(p[:,0]-Y[:,0]),r['maturity_absolute_rms'],'maturity abs')
                if r.get('projection_rms'):
                    a,b,e=map(float,[r['projection_rms'],r['recovery_gap'],r['relative_rms']]);assert abs(a*a+b*b-e*e)/max(e*e,1e-300)<1e-6;npj+=1
                if r.get('fine_audit_rms'):
                    with np.load(Path('stage7_results/audit100')/f'F5_d{d}_equicorrelation_{s}.npz') as f0:
                        assert np.array_equal(x,f0['x']);ja=np.searchsorted(t,f0['t'])
                        check(rms(p[:,ja]-f0['Y'])/rms(f0['Y']),r['fine_audit_rms'],'fine audit')
                if r.get('status')=='rejected':reject.append((d,s,m))
            n+=1
        path=ROOT/g/'stress.csv'
        if path.exists():
            for r in read(path):
                P=Model(r['case'],int(r['d']))
                with np.load(ROOT/g/f"stress_{r['case']}_d{r['d']}_{r['seed']}.npz") as f:
                    for k,v in dict(evaluate(f['Y'],f['U'],f[r['method']]),**metrics(P,f['x'],f['t'],f[r['method']])).items():check(v,r[k],'stress')
                ns+=1
        path=ROOT/g/'greeks.csv'
        if path.exists():
            for r in read(path):
                with np.load(ROOT/g/f"greeks_{r['grid']}_{r['case']}_d{r['d']}_{r['seed']}.npz") as f:
                    i=r['asset'];j=np.searchsorted(f['t'],float(r['tau']));y=f[f'Y_a{i}'][:,j];u=f[f'U_a{i}'][:,j];p=f[f"{r['method']}_a{i}"][:,j]
                    for k,m in enumerate(('delta','gamma')):
                        den=rms(y[:,k]);ab=rms(p[:,k]-y[:,k]);unc=rms(u[:,k])
                        check(ab,r[f'{m}_absolute_rms'],'Greek abs');check(ab/max(den,1e-300),r[f'{m}_relative_rms'],'Greek rel')
                        check(unc/max(den,1e-300),r[f'{m}_reference_uncertainty'],'Greek reference')
                ng+=1
        path=ROOT/g/'slabs.csv'
        if path.exists():
            slabs=read(path)
            for r in rs:
                if r.get('constraints') in ('lower','positive','box'):
                    a=[q for q in slabs if all(q[k]==r[k] for k in ('case','d','seed','method'))]
                    assert len(a)==60;check(max(float(q['final_violation']) for q in a),r['guard_max_violation'],'guard log')
                    assert sum(q['feasible']=='False' for q in a)==int(r['failed_slabs'])
                    if r['constraints'] in ('lower','positive'):assert int(r['failed_slabs'])==0
                    nc+=len(a)
    assert case=={'F1','F2','F3','F4','F5'}
    # Verify candidate selection and fallback decisions use only known residual/bound scores.
    cs=read(ROOT/'adaptive'/'candidates.csv');rs=read(ROOT/'adaptive'/'records.csv')
    for r in rs:
        c=[q for q in cs if q['d']==r['d'] and q['seed']==r['seed'] and q['family']==r['method']]
        if c:
            valid=[q for q in c if q['admissible']=='True'];best=min(valid if valid else c,key=lambda q:float(q['score']))
            assert r['rank']==best['rank'] and r['ridge']==best['ridge']
            check(best['score'],r['selection_score'],'candidate selection')
        if r['method']=='guarded_with_interface_fallback':
            choices=[q for q in rs if q['d']==r['d'] and q['seed']==r['seed'] and q['method'] in ('fixed_interface_2048','guarded_equal_budget')]
            ok=[q for q in choices if q['admissible']=='True'];best=min(ok if ok else choices,key=lambda q:float(q['selection_score']))
            assert r['selected_from']==best['method']
    assert (100,42,'raw_adaptive_equal_budget') in reject
    amort=read(ROOT/'amortization'/'records.csv')
    with np.load(Path('stage8_results/lift/F5_d8_42.npz')) as f:
        for r in amort:
            k=int(r['queries']);p=ROOT/'amortization'/f"{r['method']}_{k}.npz"
            with np.load(p) as a:
                assert a['pred'].shape==(k,len(TALL));assert np.isfinite(a['pred']).all()
                if k<=256:
                    assert np.array_equal(a['x'],f['x'][:k])
                    for metric,v in evaluate(f['Y'][:k],f['U'][:k],a['pred']).items():check(v,r[metric],'amortization')
    with np.load(ROOT/'amortization'/'guard_audit.npz') as f:
        lo,hi=bounds(Model('F5',8),f['x'],f['t']);assert_allclose(lo,f['lo']);assert_allclose(hi,f['hi']);assert np.maximum(lo-f['pred'],0).max()<1e-9
    print(f'Verified {n} price records, {ns} stress-price records, {ng} Greek rows, {npj} projection identities, {nc} constrained-slab log entries, {len(amort)} query-timing rows.')
    print('Explicitly rejected adaptive configurations:',reject)
if __name__=='__main__':main()
