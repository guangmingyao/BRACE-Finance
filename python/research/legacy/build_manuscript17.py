"""Generate Stage17 manuscript evidence from archived run records."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import json,csv,math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path('stage17_results');P=Path('stage17_paper')
def read(folder):
    return pd.concat([pd.read_csv(p) for p in sorted(folder.glob('*.csv'))],ignore_index=True)
def sci(v):
    if v==0:return '$0$'
    a,e=f'{v:.2e}'.split('e');return f'${a}\\times10^{{{int(e)}}}$'
def row(*a):return ' & '.join(map(str,a))+r' \\'
def tab(name,rows):(P/'tables'/f'{name}.tex').write_text('% Generated from Stage 17 archived CSVs.\n'+'\n'.join(rows)+'\n')
a=read(R/'records');b=read(R/'competition');s=pd.read_csv(R/'stability.csv')
assert len(a)==144 and len(b)==63 and len(s)==36
metrics=['relative_rms','near_rms','narrow_relative_rms','projection_rms','recovery_gap','ordinary_probe_residual','transported_probe_residual','factor_seconds','recovery_seconds']
m=a.groupby(['case','d','variant'])[metrics].agg(['median','max']);m.columns=['_'.join(k) for k in m.columns];m.to_csv(R/'resolution_summary.csv')
c=b.groupby(['case','d','method'])[['relative_rms','reference_uncertainty','offline_seconds','online_seconds','total_seconds']].agg(['median','max']);c.columns=['_'.join(k) for k in c.columns];c.to_csv(R/'competition_summary.csv')
def agg(case,d,v,key='relative_rms',stat='median'):
    return m.loc[(case,d,v),key+'_'+stat]
cases=[('F1',1),('F2',8),('F3',8),('F4',8),('F5',8),('F5',100)]
varlist=['cap12','cap24','baseline','rows256','rows512','rows2048','slabs15','slabs30','slabs120','degree3','degree9']
lab=['Action cap 12','Action cap 24','Baseline','Rows 256','Rows 512','Rows 2048','Slabs 15','Slabs 30','Slabs 120','Degree 3','Degree 9']
tab('resolution17',[row(l,*[sci(agg(k,d,v)) for k,d in cases]) for l,v in zip(lab,varlist)])
tab('res_worst17',[row(l,*[sci(agg(k,d,v,stat='max')) for k,d in cases]) for l,v in zip(lab,varlist)])
tab('rank17',[row(f'{k}, {d}D',*[int(a[(a.case==k)&(a.d==d)&(a.variant==v)].loc[:,'rank'].median()) for v in ('cap12','cap24','baseline')],*[sci(agg(k,d,v,'projection_rms')) for v in ('cap12','cap24','baseline')]) for k,d in cases])
tab('transport17',[row(n,*[sci(agg('F5',100,name,stat=stat)) for name in [('rows'+str(n) if n!=1024 else 'baseline'), 'transport'+str(n)] for stat in ('median','max')],sci(agg('F5',100,'transport'+str(n),'transported_probe_residual'))) for n in (256,512,1024,2048)])
tab('stability17',[row(int(seed),f'{g.instantaneous_abscissa.iloc[0]:.2f}',*[f'{g[g.slabs==J].peak_map_norm.iloc[0]:.3g}' for J in (15,30,60,120)],*[sci(float(a[(a.d==100)&(a.seed==seed)&(a.variant==v)].relative_rms.iloc[0])) for v in ('baseline','slabs120')]) for seed,g in s[s.d==100].groupby('seed')])
names=['fixed','transport','mc10','mc12','mc14','pca_rqmc10','pca_rqmc12','pca_rqmc14','conditional_rqmc10','conditional_rqmc12','conditional_rqmc14','quadrature12x48','quadrature24x96']
def name(k):
    if k=='fixed':return 'BRACE fixed'
    if k=='transport':return 'BRACE + transport'
    if k.startswith('quad'):return 'GH/GL $'+k[10:].replace('x',r'\times')+'$'
    return ('MC' if k.startswith('mc') else 'PCA RQMC' if k.startswith('pca') else 'Conditional RQMC')+f' $2^{{{k[-2:]}}}\\times4$'
for case,d in [('F4',8),('F5',100)]:
    rows=[]
    for k in names:
        if (case,d,k) not in c.index:continue
        r=c.loc[(case,d,k)];rows.append(row(name(k),sci(r.relative_rms_median),sci(r.relative_rms_max),f'{r.offline_seconds_median:.3f}',f'{r.online_seconds_median:.3f}',f'{r.total_seconds_median:.3f}'))
    tab('comp'+case+'17',rows)
# Numerical probe values are absolute RMS, not an integral in time.
tab('probes17',[row(l,sci(agg('F5',100,v,'projection_rms')),sci(agg('F5',100,v,'recovery_gap')),sci(agg('F5',100,v,'transported_probe_residual')),sci(agg('F5',100,v,'near_rms',stat='max'))) for l,v in zip(lab,varlist)])
# Each seed is retained; no pooled pseudo-independent observations.
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42})
fig,axs=plt.subplots(2,2,figsize=(8,5.8),layout='constrained')
colors=['#0072B2','#D55E00','#009E73']
axes=[('Rank cap',[12,24,36],['cap12','cap24','baseline']),('Recovery rows',[256,512,1024,2048],['rows256','rows512','baseline','rows2048']),('Graded slabs',[15,30,60,120],['slabs15','slabs30','baseline','slabs120']),('Time degree',[3,6,9],['degree3','baseline','degree9'])]
for ax,(label,x,vv) in zip(axs.ravel(),axes):
    for (k,d),col in zip([('F4',8),('F5',8),('F5',100)],colors):
        y=np.array([agg(k,d,v) for v in vv]);yhi=np.array([agg(k,d,v,stat='max') for v in vv]);ylo=np.array([a[(a.case==k)&(a.d==d)&(a.variant==v)].relative_rms.min() for v in vv])
        ax.errorbar(x,y,yerr=np.vstack([y-ylo,yhi-y]),color=col,marker='o',capsize=2,lw=1.1,label=f'{k}, {d}D')
    ax.set(yscale='log',xlabel=label,ylabel='Relative price RMS');ax.set_xticks(x);ax.set_xticklabels(x);ax.grid(axis='y',alpha=.18)
axs[0,0].legend(loc='upper right',fontsize=8)
fig.savefig(P/'figures/resolution17.pdf');plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(8,3.3),layout='constrained')
for seed,col in zip((1245,1345,1445),colors):
    g=s[(s.d==100)&(s.seed==seed)].sort_values('slabs')
    axs[0].plot(g.slabs,g.peak_map_norm,marker='o',label=str(seed),color=col)
    q=a[(a.d==100)&(a.seed==seed)].set_index('variant')
    axs[1].plot([15,30,60,120],[q.loc[k,'relative_rms'] for k in ('slabs15','slabs30','baseline','slabs120')],marker='o',label=str(seed),color=col)
for ax,label in zip(axs,['Peak homogeneous map norm','Relative price RMS']):
    ax.set(xlabel='Graded slabs',yscale='log',ylabel=label);ax.set_xticks([15,30,60,120]);ax.grid(axis='y',alpha=.18)
axs[0].legend(title='Seed',fontsize=8)
fig.savefig(P/'figures/stability17.pdf');plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(8,3.4),layout='constrained')
for ax,(case,d) in zip(axs,[('F4',8),('F5',100)]):
    for k,style,col,label in [('mc','o','#999999','MC'),('pca_rqmc','s','#0072B2','PCA RQMC'),('conditional_rqmc','^','#009E73','Conditional RQMC'),('quadrature','D','#CC79A7','Quadrature')]:
        gg=c.loc[case,d];ids=[x for x in gg.index if x.startswith(k)]
        if ids:
            g=gg.loc[ids].sort_values('total_seconds_median');ax.plot(g.total_seconds_median,g.relative_rms_median,marker=style,color=col,label=label,lw=1)
    for k,marker in [('fixed','P'),('transport','X')]:
        g=c.loc[case,d,k];ax.scatter(g.total_seconds_median,g.relative_rms_median,marker=marker,s=55,color='#D55E00',label='BRACE '+k)
    ax.set(xscale='log',yscale='log',title=f'{case}, {d}D',xlabel='Complete batch time (s)',ylabel='Relative price RMS');ax.grid(alpha=.15);ax.legend(fontsize=7,loc='best')
fig.savefig(P/'figures/competition17.pdf');plt.close(fig)
print('Generated Stage17 summaries, 8 tables, 3 figures; fits:',len(a),'; controls:',len(b),'; diagnostics:',len(s))
