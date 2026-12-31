"""Reproducible summaries: stage comparison, scaling, sampling, Greeks.
All raw results remain intact; refined truth is preferred for high-d prices."""
import argparse,csv
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_stage6 import write_csv

def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def median(rr,k):
    a=[float(r[k]) for r in rr if r.get(k) not in (None,'')]
    return float(np.median(a)) if a else np.nan
def summarize(folder,rows):
    by=defaultdict(list)
    for r in rows:by[r['case'],r['d'],r['correlation'],r['method']].append(r)
    out=[]
    for (c,d,corr,m),rr in by.items():
        r=dict(study=folder,case=c,d=int(d),correlation=corr,method=m,seeds=len(rr))
        for k in ['rank','relative_rms','near_rms','maturity_rms','total_seconds','offline_seconds','online_seconds','reference_uncertainty','negative_fraction','selection_score']:
            r['median_'+k]=median(rr,k)
        # A rank >= (n_validation/2) renders a sample oracle optimistic,
        # and rank >= n_validation makes zero fit a vacuous diagnostic.
        valid=all(z.get('rank') and int(float(z['validation']))>=2*int(float(z['rank'])) for z in rr)
        r['projection_adequately_sampled']=bool(valid)
        for k in ['projection_rms','recovery_gap']:
            r['median_'+k]=median(rr,k) if valid else np.nan
        out.append(r)
    return out

def greek_summaries(root):
    rows=[]
    # F1/F2 from regression; F3/F5 refined collective reference.
    rows+=[dict(r,study='regression') for r in read(root/'regression/greeks.csv') if r['case'] in ('F1','F2')]
    rows+=[dict(r,study='refined_greeks') for r in read(root/'refined_greeks/greeks.csv')]
    # Compare F4 compact and dual on the *same* 32-state subset by seed.
    for seed in (42,142,242):
        name=f'greeks_F4_d8_equicorrelation_{seed}.npz'
        with np.load(root/'f4_dual'/name) as dual,np.load(root/'f4_8'/name) as compact:
            x=dual['x'];n=len(x);np.testing.assert_array_equal(x,compact['x'][:n])
            y=dual['Y_a0'];u=dual['U_a0'];t=dual['t']
            for study,f in [('f4_compact_matched',compact),('f4_dual_matched',dual)]:
                for key in f.files:
                    if key in ('x','t','Y_a0','U_a0'):continue
                    p=f[key][:n];m=key.rsplit('_a',1)[0]
                    for j,tm in enumerate(t):
                        den=np.sqrt(np.mean(y[:,j]**2,axis=0));err=np.sqrt(np.mean((p[:,j]-y[:,j])**2,axis=0))/np.maximum(den,1e-300)
                        un=np.sqrt(np.mean(u[:,j]**2,axis=0))/np.maximum(den,1e-300)
                        rows.append(dict(study=study,case='F4',d=8,correlation='equicorrelation',seed=seed,method=m,asset=0,tau=tm,
                           delta_relative_rms=err[0],gamma_relative_rms=err[1],delta_reference_uncertainty=un[0],gamma_reference_uncertainty=un[1]))
    by=defaultdict(list)
    for r in rows:by[r['study'],r['case'],int(r['asset']),r['method'],float(r['tau'])].append(r)
    out=[]
    for (s,c,i,m,t),rr in by.items():
        row=dict(study=s,case=c,asset=i,method=m,tau=t,seeds=len(rr))
        for k in ['delta_relative_rms','gamma_relative_rms','delta_reference_uncertainty','gamma_reference_uncertainty']:row['median_'+k]=median(rr,k)
        out.append(row)
    return rows,out

def main():
 p=argparse.ArgumentParser();p.add_argument('--input',type=Path,default=Path('stage7_results'));p.add_argument('--output',type=Path,default=Path('stage7_results/summary'));a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
 root=a.input;studies=['f4_8','f4_accurate','f4_dual','f4_scale','f4_dual_scale','f5_8','refined_f5_8','refined_scale','sampling','refined_corr_signed','refined_corr_independent','refined_corr_ar1','regression']
 rows=[];raw=[]
 for folder in studies:
    rr=read(root/folder/'records.csv');rows+=summarize(folder,rr);raw+=[dict(r,study=folder) for r in rr]
 write_csv(a.output/'medians.csv',rows)
 ref=[]
 for folder in ['refined_f5_8','refined_scale','refined_corr_signed','refined_corr_independent','refined_corr_ar1']:
    ref+=read(root/folder/'reference_audit.csv')
 write_csv(a.output/'reference_refinement.csv',ref)
 # Within-seed pairs for uniform versus importance (identical truth/grid).
 baseline={(r['d'],r['seed'],r['method']):r for r in read(root/'refined_scale/records.csv')}
 pairs=[]
 for r in read(root/'sampling/records.csv'):
    m=r['method'].split('_',1)[1];b=baseline.get((r['d'],r['seed'],m))
    if b:
        pairs.append(dict(d=r['d'],seed=r['seed'],method=r['method'],base_method=m,baseline_rms=b['relative_rms'],
                    new_rms=r['relative_rms'],paired_gain=float(b['relative_rms'])/float(r['relative_rms']),
                    cost_ratio=float(r['total_seconds'])/float(b['total_seconds']),active_training_fraction=r['active_training_fraction']))
 write_csv(a.output/'sampling_pairs.csv',pairs)
 # Stage 6 vs Stage 7 matched reference and validation (not refined F5).
 old=read(Path('stage6_results/main/records.csv'));compare=[]
 for c,folder in [('F4','f4_8'),('F4','f4_dual'),('F4','f4_accurate'),('F5','f5_8')]:
    for r in read(root/folder/'records.csv'):
        if r['method'] not in ('actions18','expanded_full','residual_selected18'):continue
        b=next(o for o in old if o['case']==c and o['seed']==r['seed'] and o['method']==('enriched_full' if r['method']=='expanded_full' else 'shifted_only'))
        compare.append(dict(case=c,study=folder,seed=r['seed'],method=r['method'],stage6_method=b['method'],
                 stage6_rms=b['relative_rms'],stage7_rms=r['relative_rms'],stage6_total=b['total_seconds'],stage7_total=r['total_seconds'],
                 stage6_rank=b['rank'],stage7_rank=r['rank'],paired_accuracy_gain=float(b['relative_rms'])/float(r['relative_rms']),
                 paired_speedup=float(b['total_seconds'])/float(r['total_seconds'])))
 write_csv(a.output/'stage6_stage7_comparison.csv',compare)
 g,gmed=greek_summaries(root);write_csv(a.output/'greeks_matched.csv',g);write_csv(a.output/'greek_medians.csv',gmed)
 # Residual-based selection cannot see reference pricing error. Record wins
 # against the inherited action rank, without claiming the score is an oracle.
 sel=[]
 for folder in ('f4_8','f4_dual','refined_f5_8','refined_scale','refined_corr_signed','refined_corr_independent','refined_corr_ar1'):
    rr=read(root/folder/'records.csv')
    for r in rr:
        if r['method']!='residual_selected18':continue
        b=next(z for z in rr if z['case']==r['case'] and z['d']==r['d'] and z['seed']==r['seed'] and z['method']=='actions18')
        sel.append(dict(study=folder,case=r['case'],d=r['d'],seed=r['seed'],selected=r['selected_from'],score_selected=r['selection_score'],score_base=b['selection_score'],
                        price_rms_selected=r['relative_rms'],price_rms_base=b['relative_rms'],price_gain=float(b['relative_rms'])/float(r['relative_rms'])))
 write_csv(a.output/'selection_audit.csv',sel)
 # Summary figures. Full CSV preserves all unfavorable methods.
 fig,axs=plt.subplots(2,2,figsize=(12,8.5),layout='constrained')
 bm=read(root/'grouped_benchmark.csv')
 ax=axs[0,0]
 ax.plot([int(r['d']) for r in bm],[float(r['grouped_cold_seconds']) for r in bm],'o-',label='Grouped cold')
 ax.plot([int(r['d']) for r in bm],[float(r['grouped_warm_median_seconds']) for r in bm],'o-',label='Grouped warm')
 q=[r for r in bm if np.isfinite(float(r['dense_median_seconds']))]
 ax.plot([int(r['d']) for r in q],[float(r['dense_median_seconds']) for r in q],'s--',label='Stage 6 dense')
 ax.set(title='F5: bank construction (1024 states)',xlabel='Dimension',ylabel='Seconds',yscale='log');ax.legend(fontsize=8);ax.grid(alpha=.2)
 ax=axs[0,1]
 lines=[('refined_scale','actions18','Uniform BRACE-18'),('sampling','interface_actions18','Interface BRACE-18'),('sampling','transport_actions18','Transport BRACE-18'),('refined_scale','collective_RQMC_16384x2','Collective RQMC 16k×2')]
 for study,m,label in lines:
    rr=sorted([r for r in rows if r['study']==study and r['method']==m],key=lambda r:r['d'])
    ax.plot([r['d'] for r in rr],[r['median_relative_rms'] for r in rr],'o-',label=label)
 rr=sorted([r for r in rows if r['study']=='refined_scale' and r['method']=='actions18'],key=lambda r:r['d'])
 ax.plot([r['d'] for r in rr],[r['median_reference_uncertainty'] for r in rr],':',color='gray',label='Ref. uncertainty')
 ax.set(title='F5: high-dimensional primary error',xlabel='Dimension',ylabel='Relative RMS',yscale='log');ax.legend(fontsize=8);ax.grid(alpha=.2)
 ax=axs[1,0]
 for m,label,color in [('stage5','Stage 5','#687383'),('shifted_only','Stage 6 actions','#216b93'),('enriched_full','Stage 6 expanded','#479277')]:
    rr=[r for r in old if r['case']=='F4' and r['method']==m]
    ax.scatter(median(rr,'total_seconds'),median(rr,'relative_rms'),label=label,c=color,s=55)
 for folder,label,color in [('f4_8','Stage 7 compact','#d17739'),('f4_dual','Stage 7 dual','#177452')]:
    r=next(r for r in rows if r['study']==folder and r['method']=='actions18')
    ax.scatter(r['median_total_seconds'],r['median_relative_rms'],label=label,c=color,s=55)
 r=next(r for r in rows if r['study']=='f4_8' and r['method']=='conditional_GH_GL_16x64')
 ax.scatter(r['median_total_seconds'],r['median_relative_rms'],label='Direct GH/GL',c='#923d75',marker='D',s=50)
 ax.set(title='F4: matched 8D cost/accuracy',xlabel='End-to-end seconds',ylabel='Relative RMS',xscale='log',yscale='log');ax.legend(fontsize=8);ax.grid(alpha=.2)
 ax=axs[1,1]
 for asset,name,col in [(0,'Positive asset','#216b93'),(7,'Negative asset','#ca591a')]:
    rr=sorted([r for r in gmed if r['study']=='refined_greeks' and r['case']=='F5' and r['asset']==asset and r['method']=='actions18'],key=lambda r:r['tau'])
    ax.plot([r['tau'] for r in rr],[r['median_delta_relative_rms'] for r in rr],'o-',color=col,label=name+' Δ')
    ax.plot([r['tau'] for r in rr],[r['median_gamma_relative_rms'] for r in rr],'s--',color=col,label=name+' Γ')
 ax.set(title='F5: independent Greek validation (8D)',xlabel='Time to maturity',ylabel='Relative RMS',xscale='log',yscale='log');ax.legend(fontsize=8);ax.grid(alpha=.2)
 fig.suptitle('BRACE Finance Stage 7 | scalability, accuracy and sensitivities',fontsize=15)
 fig.savefig(a.output/'stage7_summary.pdf');fig.savefig(a.output/'stage7_summary.png',dpi=180);plt.close(fig)
 print('Wrote',a.output)
if __name__=='__main__':main()
