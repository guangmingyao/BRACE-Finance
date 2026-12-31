"""Verify archived numerical comparisons independently of manuscript."""
from experiment22 import *
def main():
    check()
    count=0
    for case,d,nb in [('F3',8,1),('F5',8,1),('F5',100,3)]:
        for seed in SEEDS:
            P=Model(case,d); stem=f'{case}_d{d}_{seed}'
            with np.load(OUT/(stem+'_pred.npz')) as f,np.load(OUT/(stem+'_ref.npz')) as r:
                x=f['x']; Y=r['Y'];U=r['U']; h=r['trace']
                np.testing.assert_array_equal(f['t'],T)
                for b in range(nb):np.testing.assert_array_equal(x[b],states(d,32 if nb>1 else 64,seed+2700000+100*b))
                np.testing.assert_array_equal(h,np.stack([P.payoff(xx) for xx in x]))
                assert np.isfinite(Y).all() and np.isfinite(U).all() and np.all(U>=0)
                rows=list(csv.DictReader(open(OUT/(stem+'.csv'))))
                methods=sorted(set(a['method'] for a in rows))
                assert len(rows)==nb*(7 if nb==1 else 4)
                for method in methods:
                    ys=f[method];tr=f[method+'_trace']; assert np.isfinite(ys).all() and np.isfinite(tr).all()
                    last=0
                    for a in sorted([r for r in rows if r['method']==method],key=lambda r:int(r['batches'])):
                        k=int(a['batches']);q=metrics(ys[:k],Y[:k],U[:k],tr[:k],h[:k])
                        for key,v in q.items(): np.testing.assert_allclose(float(a[key]),v,rtol=1e-12,atol=1e-14)
                        np.testing.assert_allclose(float(a['online_cumulative_s']),last+float(a['batch_s']),rtol=1e-12)
                        np.testing.assert_allclose(float(a['total_s']),float(a['offline_s'])+float(a['online_cumulative_s']),rtol=1e-12)
                        last=float(a['online_cumulative_s']);count+=1
                    if method.startswith('Hermite'):
                        p=int(method[-1]); assert int(a['rank'])==math.comb(d+p,p)
                        fn,_=poly_fit(P,seed,p)
                        np.testing.assert_allclose(fn(x[0],T),ys[0],atol=2e-11,rtol=1e-9)
                        np.testing.assert_allclose(fn(x[0],[0.])[:,0],tr[0],atol=2e-11,rtol=1e-9)
                    else:
                        np.testing.assert_allclose(tr,h,atol=1e-13,rtol=0)
                # independently recalculate PDE comparator/BRACE prediction for each trial
                for mode in ['fixed','transport']:
                    fn,_=brace_fit(P,seed,mode)
                    actual=np.stack([fn(xx,T) for xx in x])
                    np.testing.assert_allclose(actual,f['BRACE_'+mode],atol=2e-8,rtol=2e-5)
            print('verified',stem,flush=True)
    print('Verified',count,'cumulative metric records; 9 trials; all 18 BRACE refits; all 18 polynomial refits.')
if __name__=='__main__':main()
