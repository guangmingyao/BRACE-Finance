"""Recompute the latest timing, Gamma, near-maturity and temporal-rate tables.

No simulation, reference fitting or alteration of the archived arrays.
--out selects a directory for derived records; the published snapshot is read-only.
"""
import argparse, json, re, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
import pandas as pd

R=Path(__file__).resolve().parents[1]
L=R/'research/legacy'
E=R/'paper/manuscript_evidence'
T=R/'research/standardized_timing'
def rms(a): return np.sqrt(np.mean(np.asarray(a)**2))
def close(a,b): np.testing.assert_allclose(a,b,rtol=2e-9,atol=1e-13)
def rows(label):
    items=json.loads((E/'index.json').read_text())
    item=next(i for i in items if i['kind']=='table' and label in i['labels'])
    s=(E/item['file']).read_text().split(r'\midrule',1)[1].split(r'\bottomrule',1)[0].replace(r'\midrule','')
    return [[x.strip() for x in line.split('&')] for line in re.split(r'\\\\\s*',s) if '&' in line]
def nums(cells):
    return [float(v.replace('$','').replace(r'\times10^{','e').replace('}','').strip()) for v in cells]
def rounded(a,b): np.testing.assert_allclose(a,b,rtol=.006,atol=1e-15)
def gamma(out):
    g=pd.read_csv(L/'stage15_results/greeks/records.csv')
    result=[]
    for d in (8,50,100):
        for method in ('fixed_full','fixed_no5','fixed_noanchors','fixed_transport'):
            v=g[(g.case=='F5')&(g.d==d)&(g.law=='fixed')&(g.method==method)]
            a=v.loc[v.gamma_rms.idxmax()]
            stem=f'F5_d{d}_{a.seed}_fixed'
            with np.load(L/'stage14_results'/('greeks100' if d==100 else 'greeks_other')/(stem+'_ref.npz')) as ref, np.load(L/'stage15_results/greeks'/(stem+'_pred.npz')) as pred:
                j=np.flatnonzero(ref['assets']==a.asset)[0];k=np.flatnonzero(np.isclose(ref['t'],a.tau))[0]
                y=ref['Y'][:,j,k,1];u=pred[method][:,j,k,1]
                ref_rms=rms(y);abs_rms=rms(u-y)
            close(abs_rms/ref_rms,a.gamma_rms)
            result.append(dict(case='F4',legacy_case='F5',dimension=d,method=method,groups=len(v),median_delta=v.delta_rms.median(),median_gamma=v.gamma_rms.median(),reference_gamma_rms=ref_rms,absolute_gamma_rms=abs_rms,worst_relative_gamma=a.gamma_rms,worst_seed=a.seed,asset_zero_based=a.asset,tau=a.tau))
    df=pd.DataFrame(result);df.to_csv(out/'F4_gamma_worst_group.csv',index=False)
    for row,rec in zip(rows('tab:greeks_F5'),result,strict=True):
        assert int(row[0])==rec['dimension']
        rounded(nums(row[2:]),[rec[k] for k in ('median_delta','median_gamma','reference_gamma_rms','absolute_gamma_rms','worst_relative_gamma')])
    print('PASS: 12 Gamma table rows from original group records and derivative arrays.')
def near(out):
    d=pd.concat([pd.read_csv(f) for f in sorted((L/'stage17_results/records').glob('confirmation_F5_d100_*.csv'))])
    result=[]
    for variant in ('cap12','cap24','baseline','rows256','rows512','rows2048','slabs15','slabs30','slabs120','degree3','degree9'):
        v=d[d.variant==variant];a=v.loc[v.near_rms.idxmax()] if v.index.is_unique else v.sort_values('near_rms').iloc[-1]
        stem=f'F5_d100_{int(a.seed)}'
        with np.load(L/'stage17_results/records'/('confirmation_'+stem+'_pred.npz')) as p,np.load(L/'stage15_results/confirmation'/(stem+'_reference.npz')) as ref:
            t=ref['t'];i=(t>0)&(t<=.01);y=ref['fixed_Y'][:,i];u=p['fixed__'+variant][:,i]
            ref_rms=rms(y);abs_rms=rms(u-y)
        close(abs_rms/ref_rms,a.near_rms)
        result.append(dict(case='F4',legacy_case='F5',dimension=100,variant=variant,projection=v.projection_rms.median(),recovery=v.recovery_gap.median(),transported_probe=v.transported_probe_residual.median(),reference_price_rms=ref_rms,absolute_price_rms=abs_rms,worst_relative_price=a.near_rms,worst_seed=a.seed))
    pd.DataFrame(result).to_csv(out/'F4_near_maturity_worst_group.csv',index=False)
    for row,rec in zip(rows('tab:probes17'),result,strict=True):
        rounded(nums(row[1:]),[rec[k] for k in ('projection','recovery','transported_probe','reference_price_rms','absolute_price_rms','worst_relative_price')])
    print('PASS: 11 near-maturity table rows from original price arrays and residual records.')
def temporal(out):
    files=[R/f'research/numerical_analysis/{s}/temporal_diagnostic.csv' for s in ('temporal','temporal_sequential')]
    df=pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
    df.to_csv(out/'F1_temporal_rates.csv',index=False)
    for row in rows('tab:temporal_rates_F1'):
        method='global' if row[0]=='Global' else 'sequential'
        z=df[(df.solver==method)&(df.degree==int(row[1]))].sort_values('slabs')
        rates=np.log2(z.temporal_difference.to_numpy()[:-1]/z.temporal_difference.to_numpy()[1:])
        close(rates,z.observed_slope.to_numpy()[1:])
        np.testing.assert_allclose(nums(row[2:]),rates,atol=.0051,rtol=0)
    print('PASS: 18 observed temporal rates from unrounded differences.')
def timing(out):
    subprocess.run([sys.executable,str(T/'summarize_verify.py'),str(T/'results'),'--out',str(out/'timing_recomputed')],check=True)
    df=pd.read_csv(out/'timing_recomputed/summary.csv')
    pd.testing.assert_frame_equal(df,pd.read_csv(T/'summaries/summary.csv'))
    for row in rows('tab:final_serial_all'):
        c,d,design,rank=row[:4]
        z=df[(df.benchmark==c)&(df.dimension==int(d))&(df.method=='BRACE '+design)].iloc[0]
        assert int(rank)==z['rank']
        np.testing.assert_allclose(nums(row[4:7]),z[['setup_s_median','evaluation_s_median','total_s_median']].astype(float),rtol=0,atol=.00051)
        np.testing.assert_allclose([float(i) for i in row[7].split('--')],z[['total_s_min','total_s_max']].astype(float),rtol=0,atol=.00051)
    for row,method in zip(rows('tab:comparison_F3_500D'),('BRACE fixed','Conditional RQMC 2^12 x 4','Conditional RQMC 2^14 x 4'),strict=True):
        z=df[(df.benchmark=='F3')&(df.dimension==500)&(df.method==method)].iloc[0]
        rounded(nums(row[1:2]),[z.relative_rms_median])
        np.testing.assert_allclose(nums(row[2:]),[z.total_s_median],rtol=0,atol=.00051)
    print('PASS: all standardized timing summary rows, 14 BRACE table rows and 3 F3 500D comparison rows.')
def validation():
    for n,case,folder in [('tab:balanced_F1','F1','single_asset_call'),('tab:balanced_F2','F2','geometric_basket'),('tab:balanced_F3','F3','arithmetic_basket')]:
        f=R/f'examples/{case}_{folder}/results'
        if case=='F3':
            df=pd.read_csv(f/'dimension_validation_summary.csv').sort_values('dimension')
            keys=['rank','median_rms','worst_rms','projection_rms','recovery_gap','narrow_relative_rms','reference_uncertainty']
        else:
            df=pd.read_csv(f/'independent_validation_summary.csv')
            df=df[df.method=='march60'].sort_values('d')
            keys=['rank','relative_rms_median','relative_rms_max','projection_rms_median','recovery_gap_median','narrow_relative_rms_median','reference_uncertainty_median']
        if case=='F1':keys=keys[1:]
        for row,k in zip(rows(n),keys,strict=True):
            rounded(nums(row[1:]),df[k].to_numpy())
        print(f'PASS: {case} independent validation table.')

def lift_validation():
    folder=R/'research/lift_validation/results'
    d=pd.read_csv(folder/'lift_only_summary.csv')
    d=d[d.grid=='ordinary'].reset_index(drop=True)
    for row,(_,rec) in zip(rows('tab:lift_only'),d.iterrows(),strict=True):
        assert row[0]==rec.case and int(row[1])==rec.dimension
        rounded(nums(row[2:]),rec[['lift_relative_rms_median','lift_relative_rms_worst','brace_rel_rms_median','brace_rel_rms_worst']].astype(float))
    a=pd.read_csv(folder/'F4_ablation_summary.csv')
    methods=['fixed_full','fixed_no5','fixed_shallow','fixed_source','fixed_payoff','fixed_noanchors','fixed_lean']
    for row,method in zip(rows('tab:abl_F5'),methods,strict=True):
        z=a[a.method==method].sort_values('dimension')
        rounded(nums(row[1:]),[*z.median_rms,z.worst_rms.iloc[-1]])
    print('PASS: 10 lift-only table rows and 7 F4 ablation rows.')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    index=json.loads((E/'index.json').read_text())
    assert sum(i['kind']=='table' for i in index)==35 and sum(i['kind']=='figure' for i in index)==12
    for item in index:
        assert (E/item['file']).is_file()
        for asset in item.get('assets',[]): assert (E/asset).is_file(),asset
    gamma(out);near(out);temporal(out);timing(out);validation();lift_validation()
    print('PASS: table/figure snapshot asset inventory.')
if __name__=='__main__': main()
