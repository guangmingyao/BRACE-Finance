"""Regenerate Stage 11 tabular and graphical summaries from raw records."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from blend10 import read
from report_stage10 import reduce
from run_stage6 import write_csv
ROOT=Path('stage11_results');OUT=ROOT/'summary'
GROUPS=('f5','f4','regression','scale_50','scale_100')
METHODS=['price_dense','fixed_diverse','fixed_hybrid','pool_hybrid','pool_elastic','stage10_dense','global_screened','global_coverage']
LABELS=['Price only','Diverse 64','Hybrid 64','Hybrid 128','Elastic 128','Dense parent','Global RMS','Global coverage']
COLORS=['#4c566a','#72b7b2','#54a24b','#a1c9f4','#f58518','#e45756','#4c78a8','#9b72aa']
def gather(name):
    return [r for g in GROUPS if (ROOT/g/name).exists() for r in read(ROOT/g/name)]
def main():
    OUT.mkdir(exist_ok=True);r=gather('records.csv');write_csv(OUT/'all_records.csv',r)
    metrics=['relative_rms','projection_rms','recovery_gap','near_rms','near_absolute_rms','maturity_absolute_rms','reference_uncertainty','fine_audit_rms','fine_reference_uncertainty','negative_fraction','lower_fraction','upper_fraction','delta_lower_fraction','delta_upper_fraction','convex_fraction','delta_lower_rms','delta_upper_rms','convex_rms','delta_lower_max','delta_upper_max','convex_max','independent_residual_score','transport_residual_score','screen_ratio','mu_ratio','transport_ratio','screen_objective','coverage_objective','local_score_ratio','accepted_updates','accepted_elastic','accepted_diverse','accepted_full','local_cap_failures','local_fallbacks','max_local_ratio']
    a=reduce(r,['case','d','method'],metrics);write_csv(OUT/'price_shape_summary.csv',a)
    old=[]
    for g in GROUPS:
        old.extend(dict(q,stage='10') for q in read(Path('stage10_results')/g/'records.csv') if q['method'] in ['stage9_lower','anchor_unconstrained','anchor_price_dense','shape_coarse','shape_dense'])
    old.extend(dict(q,stage='10') for q in read(Path('stage10_results/blend/records.csv')))
    comp=reduce(old+[dict(q,stage='11') for q in r],['stage','case','d','method'],metrics)
    write_csv(OUT/'stage10_stage11_comparison.csv',comp)
    g=gather('greeks.csv');write_csv(OUT/'greek_summary.csv',reduce(g,['case','d','method','grid','asset','tau'],['delta_relative_rms','gamma_relative_rms','delta_absolute_rms','gamma_absolute_rms','delta_reference_uncertainty','gamma_reference_uncertainty']))
    st=gather('stress.csv');write_csv(OUT/'stress_price_summary.csv',reduce(st,['case','d','method'],['relative_rms','near_rms','reference_uncertainty','negative_fraction']))
    logs=gather('slabs.csv');q=[]
    for key in sorted(set((z['case'],z['d'],z['method']) for z in logs)):
        ss=[z for z in logs if tuple(z[k] for k in ('case','d','method'))==key];o=dict(zip(('case','d','method'),key),n_slabs=len(ss))
        for k in range(4):
            for tag in ('enforced_fraction','audit_fraction'):
                o[f'{tag}_{k}_mean']=np.mean([float(z[f'{tag}_{k}']) for z in ss])
            for tag in ('enforced_max','audit_max'):
                o[f'{tag}_{k}_worst']=np.max([float(z[f'{tag}_{k}']) for z in ss])
        if ss[0].get('local_budget') not in ('',None):
            o.update(local_cap_failures=sum(float(z['local_residual'])>float(z['local_cap'])+1e-10*max(1.,float(z['local_cap'])) for z in ss),
                     local_fallbacks=sum(int(z['local_fallback']) for z in ss),accepted_updates=sum(int(z['accepted_updates']) for z in ss),
                     accepted_diverse=sum(int(z['accepted_diverse']) for z in ss),accepted_full=sum(int(z['accepted_full']) for z in ss),accepted_elastic=sum(int(z['accepted_elastic']) for z in ss))
        q.append(o)
    write_csv(OUT/'temporal_audit.csv',q)
    ww=[]
    for z in r:
        if z['method'] in ['global_screened','global_coverage']:
            ww.append(dict(case=z['case'],d=z['d'],seed=z['seed'],method=z['method'],mu_ratio=z['mu_ratio'],transport_ratio=z['transport_ratio'],
                screen_ratio=z['screen_ratio'],opt_success=z['opt_success'],fallback=z['fallback'],**json.loads(z['screen_weights'])))
    write_csv(OUT/'screen_weights.csv',ww)
    audit=[]
    for f in ['residual_audit_nonf4','residual_audit_f4']:
        audit.extend(read(ROOT/f/'records.csv'))
    write_csv(OUT/'out_of_screen_residuals.csv',audit)
    write_csv(OUT/'out_of_screen_summary.csv',reduce(audit,['case','d','method','law'],['audit_residual','ratio']))
    cost=read(ROOT/'cost'/'records.csv');cc=reduce(cost,['method','family'],['relative_rms','online_seconds','total_seconds','offline_seconds']);write_csv(OUT/'cost_medians.csv',cc);write_csv(OUT/'accuracy_matched_frontier.csv',read(ROOT/'cost'/'frontier.csv'))
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    for measure,unit,name in [('delta_lower_fraction',100.,'delta_frequency'),('convex_rms',1.,'convex_rms')]:
        fig,axs=plt.subplots(1,2,figsize=(10,4.8),constrained_layout=True)
        for ax,case in zip(axs,('F4','F5')):
            for m,label,col in zip(METHODS,LABELS,COLORS):
                z=next(z for z in a if z['case']==case and z['d']=='8' and z['method']==m)
                ax.scatter(z['relative_rms_median'],unit*z[measure+'_median'],label=label,color=col,s=53)
                rr=[q for q in r if q['case']==case and q['d']=='8' and q['method']==m]
                ax.scatter([float(q['relative_rms']) for q in rr],[unit*float(q[measure]) for q in rr],color=col,s=15,alpha=.45)
            ax.set(xscale='log',xlabel='Primary relative price RMS',ylabel='Signed Delta violation (%)' if unit==100 else 'Convexity violation RMS',title=f'{case}, 8D (3 seeds)');ax.grid(alpha=.2)
        h,l=axs[0].get_legend_handles_labels();fig.legend(h,l,loc='outside lower center',ncol=4,frameon=False)
        fig.savefig(OUT/f'price_vs_{name}.png',dpi=185);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(11.5,4.7),constrained_layout=True)
    for ax,case in zip(axs,('F4','F5')):
        oo=[next(z for z in a if z['case']==case and z['d']=='8' and z['method']==m) for m in METHODS];x=np.arange(len(METHODS))
        ax.bar(x-.18,[z['projection_rms_median'] for z in oo],.36,label='Projection RMS',color='#4c78a8')
        ax.bar(x+.18,[z['recovery_gap_median'] for z in oo],.36,label='Recovery gap',color='#e45756');ax.set(yscale='log',title=case+' 8D',ylabel='Relative RMS',xticks=x,xticklabels=['Price','Div64','Hy64','Hy128','El128','Dense','GRMS','GCov']);ax.tick_params(axis='x',rotation=35);ax.grid(axis='y',alpha=.2)
    axs[0].legend(frameon=False);fig.savefig(OUT/'projection_recovery.png',dpi=185);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(11,4.8),constrained_layout=True)
    for ax,key in zip(axs,('total_seconds','online_seconds')):
        direct=sorted([z for z in cc if z['family']=='collective'],key=lambda z:z[key+'_median'])
        ax.plot([z[key+'_median'] for z in direct],[z['relative_rms_median'] for z in direct],'o-',color='#243238',label='Collective RQMC')
        for m,l,col in zip(METHODS,LABELS,COLORS):
            z=next(o for o in cc if o['method']==m);ax.scatter(z[key+'_median'],z['relative_rms_median'],color=col,s=45,label=l)
        ax.set(xscale='log',yscale='log',xlabel=key.replace('_',' ')+' (256 states)',ylabel='Primary relative price RMS',title='First batch' if key=='total_seconds' else 'Repeated inference');ax.grid(alpha=.2)
    h,l=axs[-1].get_legend_handles_labels();fig.legend(h,l,loc='outside lower center',ncol=5,frameon=False)
    fig.savefig(OUT/'matched_cost_ladder.png',dpi=185);plt.close(fig)
    # Paired screen vs audit ratios for each replicate and global objective.
    fig,axs=plt.subplots(1,2,figsize=(11,4.8),constrained_layout=True)
    for ax,law in zip(axs,('uniform','transport')):
        for method,col in [('global_screened','#4c78a8'),('global_coverage','#9b72aa')]:
            xx=[];yy=[]
            for z in audit:
                if z['method']!=method or z['law']!=law:continue
                q=next(q for q in ww if all(q[k]==z[k] for k in ('case','d','seed','method')))
                xx.append(float(q['mu_ratio' if law=='uniform' else 'transport_ratio']));yy.append(float(z['ratio']))
            ax.scatter(xx,yy,color=col,label=method.replace('_',' '),s=38,alpha=.8)
        ax.axhline(1.1,ls='--',color='#e45756',label='10% budget');ax.axvline(1.1,ls=':',color='#666666')
        ax.set(xlabel='Selection residual ratio',ylabel='Fresh audit residual ratio',title=law.capitalize()+' law');ax.grid(alpha=.2)
    axs[0].legend(frameon=False);fig.savefig(OUT/'residual_budget_generalization.png',dpi=185);plt.close(fig)
    print('Summary tables and five figures:',OUT)
if __name__=='__main__':main()
