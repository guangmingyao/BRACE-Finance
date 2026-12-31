"""Generate all Stage 10 summary tables and plots from archived raw records."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from blend10 import read,BLEND
from run_stage6 import write_csv
ROOT=Path('stage10_results');OUT=ROOT/'summary'
BASE=['f5','f4','regression','scale_50','scale_100']
METHODS=['stage9_lower','anchor_unconstrained','anchor_price_dense','shape_coarse','shape_dense',BLEND]
LABELS=['S9 lower (37)','Enriched free','Enriched price','Shape coarse','Shape dense','Residual blend']
COLORS=['#4c566a','#4c78a8','#72b7b2','#f58518','#e45756','#9b72aa']
def gather(file):
    return [r for g in BASE+['blend'] if (ROOT/g/file).exists() for r in read(ROOT/g/file)]
def reduce(rows,keys,cols):
    out=[]
    for v in sorted(set(tuple(r[k] for k in keys) for r in rows)):
        g=[r for r in rows if tuple(r[k] for k in keys)==v];a=dict(zip(keys,v));a['n']=len(g)
        for col in cols:
            z=np.array([float(r[col]) for r in g if r.get(col) not in ('',None)])
            if len(z):a[col+'_median']=np.median(z);a[col+'_min']=z.min();a[col+'_max']=z.max()
        out.append(a)
    return out
def main():
    OUT.mkdir(exist_ok=True);r=gather('records.csv');metrics=['relative_rms','projection_rms','recovery_gap','near_rms','near_absolute_rms','maturity_absolute_rms','reference_uncertainty','fine_audit_rms','fine_reference_uncertainty','negative_fraction','lower_fraction','upper_fraction','delta_lower_fraction','delta_upper_fraction','convex_fraction','delta_lower_rms','delta_upper_rms','convex_rms','delta_lower_max','delta_upper_max','convex_max','independent_residual_score','independent_residual_upper_bound','weight']
    a=reduce(r,['case','d','method'],metrics);write_csv(OUT/'price_shape_summary.csv',a);write_csv(OUT/'all_primary_records.csv',r)
    g=gather('greeks.csv');write_csv(OUT/'greek_summary.csv',reduce(g,['case','d','method','grid','asset','tau'],['delta_relative_rms','gamma_relative_rms','delta_absolute_rms','gamma_absolute_rms','delta_reference_uncertainty','gamma_reference_uncertainty']))
    s=gather('stress.csv');write_csv(OUT/'stress_price_summary.csv',reduce(s,['case','d','method'],['relative_rms','near_rms','reference_uncertainty','negative_fraction']))
    fd=[r for g in BASE if (ROOT/g/'fd_audit.csv').exists() for r in read(ROOT/g/'fd_audit.csv')]
    write_csv(OUT/'analytic_vs_fd.csv',reduce(fd,['case','d','method','grid','asset','tau'],['delta_fd_abs','gamma_fd_abs','delta_fd_rel','gamma_fd_rel','analytic_bank_seconds','fd_bank_seconds']))
    logs=[r for g in BASE for r in read(ROOT/g/'slabs.csv')]
    q=[]
    for key in sorted(set((r['case'],r['d'],r['method']) for r in logs)):
        g=[r for r in logs if tuple(r[k] for k in ('case','d','method'))==key];o=dict(zip(('case','d','method'),key),n_slabs=len(g))
        for k in range(4):
            for tag in ('enforced_fraction','audit_fraction','bernstein_poly_fraction','bernstein_screen_fraction'):
                o[f'{tag}_{k}_mean']=np.mean([float(r[f'{tag}_{k}']) for r in g])
            for tag in ('enforced_max','audit_max','interp_defect_max'):
                o[f'{tag}_{k}_worst']=np.max([float(r[f'{tag}_{k}']) for r in g])
        q.append(o)
    write_csv(OUT/'temporal_audit.csv',q)
    cost=read(ROOT/'cost'/'records.csv');cc=reduce(cost,['method','family'],['relative_rms','online_seconds','total_seconds','offline_seconds'])
    write_csv(OUT/'cost_medians.csv',cc)
    front=read(ROOT/'cost'/'frontier.csv');write_csv(OUT/'accuracy_matched_frontier.csv',front)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axs=plt.subplots(1,2,figsize=(10,4.6),constrained_layout=True)
    for ax,case in zip(axs,('F4','F5')):
        for m,l,col in zip(METHODS,LABELS,COLORS):
            o=next(z for z in a if z['case']==case and z['d']=='8' and z['method']==m)
            ax.scatter(o['relative_rms_median'],100*o['delta_lower_fraction_median'],label=l,color=col,s=53,zorder=3)
            raw=[z for z in r if z['case']==case and z['d']=='8' and z['method']==m]
            ax.scatter([float(z['relative_rms']) for z in raw],[100*float(z['delta_lower_fraction']) for z in raw],color=col,s=13,alpha=.5)
        ax.set(xscale='log',xlabel='Primary relative price RMS',ylabel='Signed-Delta lower violation (%)',title=f'{case}, 8D (3 seeds)')
        ax.grid(alpha=.2)
    handles,labels=axs[0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncol=3,frameon=False)
    fig.savefig(OUT/'shape_price_tradeoff.png',dpi=190);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(11,4.7),constrained_layout=True)
    for ax,case in zip(axs,('F4','F5')):
        oo=[next(z for z in a if z['case']==case and z['d']=='8' and z['method']==m) for m in METHODS]
        x=np.arange(len(METHODS));ax.bar(x-.18,[z['projection_rms_median'] for z in oo],.36,label='Projection error',color='#4c78a8')
        ax.bar(x+.18,[z['recovery_gap_median'] for z in oo],.36,label='Recovery gap',color='#e45756')
        ax.set(yscale='log',title=case+' 8D',ylabel='Relative RMS',xticks=x,xticklabels=['S9','Free','Price','Coarse','Dense','Blend']);ax.grid(axis='y',alpha=.2)
    axs[0].legend(frameon=False);fig.savefig(OUT/'projection_recovery.png',dpi=190);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(10,4.6),constrained_layout=True)
    for ax,key in zip(axs,('total_seconds','online_seconds')):
        direct=sorted([z for z in cc if z['family']=='collective'],key=lambda z:z[key+'_median'])
        ax.plot([z[key+'_median'] for z in direct],[z['relative_rms_median'] for z in direct],'o-',label='Collective RQMC',color='#263238')
        for m,l,col in zip(METHODS,LABELS,COLORS):
            z=next(o for o in cc if o['method']==m);ax.scatter(z[key+'_median'],z['relative_rms_median'],label=l,color=col,s=45)
        ax.set(xscale='log',yscale='log',xlabel=key.replace('_',' ')+' (256 states)',ylabel='Primary relative price RMS',title='First batch' if key=='total_seconds' else 'Repeated inference only');ax.grid(alpha=.2)
    h,l=axs[1].get_legend_handles_labels();fig.legend(h,l,loc='outside lower center',ncol=4,frameon=False)
    fig.savefig(OUT/'matched_cost_ladder.png',dpi=190);plt.close(fig)
    print('Wrote summary tables and three plots to',OUT)
if __name__=='__main__':main()
