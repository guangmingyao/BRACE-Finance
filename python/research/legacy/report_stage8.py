"""Recreate summary CSVs and figures from saved immutable numerical results.
Only reporting; no training or selection on reference prices.
"""
import csv,json,math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_stage6 import TALL,write_csv,rms
from models import TIMES
ROOT=Path('stage8_results');OUT=ROOT/'summary'
GROUPS=['lift','f4','regression','adaptive','scale_50_interface','scale_50_transport','scale_100_interface','scale_100_transport','direct','max_audit']
METRICS=['relative_rms','near_rms','near_absolute_rms','near_reference_rms','maturity_rms','projection_rms','recovery_gap','reference_uncertainty','fine_audit_rms','fine_reference_uncertainty','negative_fraction','total_seconds','offline_seconds','online_seconds','independent_residual_score']
def read(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def med(rows,m):
    a=[float(r[m]) for r in rows if r.get(m,'')!='' and np.isfinite(float(r[m]))]
    return float(np.median(a)) if a else ''
def group(rows,keys,metrics):
    out=[]
    for k in sorted(set(tuple(r[x] for x in keys) for r in rows)):
        z=[r for r in rows if tuple(r[x] for x in keys)==k]
        out.append(dict(zip(keys,k),n=len(z),**{m:med(z,m) for m in metrics}))
    return out
def main():
    OUT.mkdir(exist_ok=True);data=[];gs=[]
    for g in GROUPS:
        for r in read(ROOT/g/'records.csv'):
            r['experiment']=g;stem=f"{r['case']}_d{r['d']}_{r['seed']}.npz"
            with np.load(ROOT/g/stem) as f:
                x=f['x'];t=f['t'];Y=f['Y'];p=f[r['method']]
                near=np.flatnonzero((t>0)&(t<=.01))
                r['near_absolute_rms']=rms(p[:,near]-Y[:,near]);r['near_reference_rms']=rms(Y[:,near])
            # A finite result is not necessarily stable. This flag is a
            # retrospective stress diagnostic, not a trained selector.
            r['stress_flag']='divergent' if float(r['relative_rms'])>1e6 else 'none'
            data.append(r)
        path=ROOT/g/'greeks.csv'
        if path.exists():
            for r in read(path):
                with np.load(ROOT/g/f"greeks_{r['case']}_d{r['d']}_{r['seed']}.npz") as f:
                    j=int(np.searchsorted(f['t'],float(r['tau'])));i=r['asset'];y=f[f'Y_a{i}'][:,j];p=f[f"{r['method']}_a{i}"][:,j]
                    for a,metric in enumerate(('delta','gamma')):
                        r[f'{metric}_absolute_rms']=rms(p[:,a]-y[:,a]);r[f'{metric}_reference_rms']=rms(y[:,a])
                r['experiment']=g;gs.append(r)
    write_csv(OUT/'all_price_records.csv',data);write_csv(OUT/'all_greek_records.csv',gs)
    summary=group(data,['experiment','case','d','method'],METRICS);write_csv(OUT/'price_medians.csv',summary)
    greek=group(gs,['experiment','case','d','method','tau'],[f'{m}_{k}' for m in ('delta','gamma') for k in ('relative_rms','absolute_rms','reference_rms','reference_uncertainty')])
    write_csv(OUT/'greek_medians.csv',greek)
    # Independent pilot assessment vs independent heldout second moment.
    alloc=read(ROOT/'adaptive'/'allocations.csv')
    for a in alloc:
        a['fitted_variance_proxy_ratio']=float(a['allocated_second_moment'])/float(a['fixed_second_moment'])
        a['independent_variance_proxy_ratio']=float(a['independent_adaptive_second_moment'])/float(a['independent_fixed_second_moment'])
    write_csv(OUT/'adaptive_variance_audit.csv',alloc)
    # Prior best methods retained, no cherry-picking of validation states.
    old=[]
    for g in ['refined_f5_8','f4_8','f4_dual','regression','refined_scale']:
        for r in read(Path('stage7_results')/g/'records.csv'):old.append(dict(experiment='stage7_'+g,**r))
    write_csv(OUT/'inherited_comparison_medians.csv',group(old,['experiment','case','d','method'],METRICS))
    def get(g,m,case=None,d=None):
        return next(r for r in summary if r['experiment']==g and r['method']==m and (case is None or r['case']==case) and (d is None or r['d']==str(d)))
    fig,ax=plt.subplots(1,2,figsize=(12,4.8),constrained_layout=True)
    for method,label in [('baseline18','Stage 7 rank 18'),('graded18','Graded time only'),('short24','Short actions (24)'),('lift_force36','Lift + source actions (36)'),('lift_only','Lift only')]:
        z=[r for r in greek if r['experiment']=='lift' and r['method']==method]
        z=sorted(z,key=lambda r:float(r['tau']))
        ax[0].loglog([float(r['tau']) for r in z],[r['gamma_relative_rms'] for r in z],marker='o',label=label)
    ax[0].set(xlabel='Time to maturity',ylabel='Relative RMS Gamma error',title='F5, 8D · 3 seeds × 2 assets');ax[0].legend(fontsize=8);ax[0].grid(alpha=.2,which='both')
    for m,mark in [('baseline18','o'),('short24','s'),('lift_force24','^'),('lift_force36','D')]:
        z=[get('lift',m),get('scale_50_interface',m),get('scale_100_interface',m)]
        ax[1].loglog([8,50,100],[r['relative_rms'] for r in z],marker=mark,label=m)
    for d in (8,50,100):
        r=get('direct' if d==8 else 'adaptive','collective_16384x2',case='F5',d=d)
        ax[1].scatter(d,r['relative_rms'],marker='X',color='black',label='Direct collective 16384×2' if d==8 else None)
    ax[1].set(xlabel='Dimension',ylabel='Primary price relative RMS',title='F5 · uniform 8D / interface 50D, 100D');ax[1].set_xticks([8,50,100],[8,50,100]);ax[1].legend(fontsize=8);ax[1].grid(alpha=.2,which='both')
    fig.savefig(OUT/'lift_and_scaling.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(1,3,figsize=(13,5.3),layout='constrained')
    methods=('uniform','interface','transport','fixed_mixture_half','fixed_mixture','adaptive_equal_budget','adaptive_full','collective_4096x2','collective_16384x2')
    names=('Uniform','Interface','Transport','Fixed 1024','Fixed 2048','Adaptive equal budget','Adaptive full','Direct 4096×2','Direct 16384×2')
    markers=('o','s','^','v','D','P','X','<','>');colors=plt.get_cmap('tab10').colors
    handles=[]
    for i,d in enumerate((50,100)):
        z=[r for r in summary if r['experiment']=='adaptive' and r['d']==str(d)]
        for j,(m,label) in enumerate(zip(methods,names)):
            r=next(r for r in z if r['method']==m)
            if r['relative_rms']>1e6:continue
            h=ax[i].scatter(r['total_seconds'],r['relative_rms'],marker=markers[j],color=colors[j],s=45,label=label)
            if i==0:handles.append(h)
        ax[i].set(xscale='log',yscale='log',xlabel='Price end-to-end seconds',ylabel='Primary relative RMS' if i==0 else '',title=f'{d}D F5')
        ax[i].grid(alpha=.2)
        if d==100:ax[i].text(.03,.97,'Equal-budget adaptive diverged',transform=ax[i].transAxes,va='top',fontsize=8,color='darkred')
    idx=np.arange(len(alloc));ax[2].bar(idx-.17,[a['fitted_variance_proxy_ratio'] for a in alloc],.34,label='Pilot assessment')
    ax[2].bar(idx+.17,[a['independent_variance_proxy_ratio'] for a in alloc],.34,label='Independent audit')
    ax[2].axhline(1,color='black',lw=1);ax[2].set_xticks(idx,[f"{a['d']}D\n{a['seed']}" for a in alloc])
    ax[2].set(ylabel='Adaptive / fixed second-moment proxy',title='Fit vs independent audit');ax[2].legend(fontsize=8)
    fig.legend(handles,names,loc='outside lower center',ncol=5,fontsize=8)
    fig.savefig(OUT/'adaptive_audit.png',dpi=180);plt.close(fig)
    # Compact exact numerical tables for the notes.
    print('F5 8D')
    for m in ('baseline18','graded18','short24','lift_force24','lift_force36','lift_only'):
        r=get('lift',m);print(m,*(f'{r[k]:.5g}' if r[k]!='' else '-' for k in ['relative_rms','near_rms','projection_rms','recovery_gap','total_seconds']))
    print('F5 scaled')
    for g in GROUPS:
        if not g.startswith('scale'):continue
        for m in ('baseline18','short24','lift_force24','lift_force36'):
            r=get(g,m);print(g,m,*(f'{r[k]:.5g}' if r[k]!='' else '-' for k in ['relative_rms','near_rms','fine_audit_rms','near_absolute_rms','total_seconds']))
if __name__=='__main__':main()
