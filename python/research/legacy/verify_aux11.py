"""Check stored independent guard-audit and out-of-screen residual records."""
from pathlib import Path
import numpy as np
from numpy.testing import assert_allclose
from blend10 import read,load
from verify_results11 import check
ROOT=Path('stage11_results')
def main():
    n=0;M=0;ex={}
    for suffix in ('nonf4','f4'):
        rr=read(ROOT/f'guard_verification_{suffix}.csv')
        groups=sorted(set(r['group'] for r in rr))
        for g in groups:
            rows=read(ROOT/g/'slabs.csv')
            d={tuple(r[k] for k in ('case','d','seed','method','slab')):r for r in rows}
            for r in [r for r in rr if r['group']==g]:
                q=d[tuple(r[k] for k in ('case','d','seed','method','slab'))]
                for k in r:
                    if k.startswith(('enforced_','audit_')):check(r[k],q[k],'guard reconstruction',atol=2e-9,rtol=2e-7)
                assert float(r['enforced_max_0'])<=1e-9;n+=1
        folder=ROOT/f'residual_audit_{suffix}'
        for r in read(folder/'records.csv'):
            s=load(folder/f"{r['case']}_d{r['d']}_{r['seed']}.npz");j=s['laws'].tolist().index(r['law']);k=s['methods'].tolist().index(r['method']);G=s['grams'][j]
            baseline=np.sqrt(G[0,0]);v=np.sqrt(G[k,k]);ratio=v/max(baseline,1e-300)
            check(v,r['audit_residual'],'fresh residual');check(baseline,r['baseline_residual'],'fresh baseline');check(ratio,r['ratio'],'fresh ratio')
            assert str(bool(v>baseline*1.1+1e-12))==r['over_10pct']
            if r['method'].startswith('global_'):ex.setdefault(r['method'],[]).append(ratio>1.1)
            M+=1
    assert n==6240 and M==208
    print('Verified',n,'independent guard audit rows and',M,'fresh residual audit rows; global exceedances', {k:(sum(v),len(v)) for k,v in ex.items()})
if __name__=='__main__':main()
