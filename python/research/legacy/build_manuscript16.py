"""Rebuild manuscript figures and LaTeX table rows from immutable Stage 15 CSVs.

No fitting, new reference prices, or parameter selection. Also validate each
record count and aggregate value against Stage 15 independently saved summary.
"""
from pathlib import Path
from collections import defaultdict
import csv,json,math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
R=ROOT/'stage15_results'; M=ROOT/'manuscript'; TAB=M/'tables'; FIG=M/'figures'
TAB.mkdir(parents=True,exist_ok=True);FIG.mkdir(parents=True,exist_ok=True)
def read(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def pool(pat):
    return [r for p in sorted(ROOT.glob(pat)) for r in read(p)]
fits=pool('stage15_results/*/*_records.csv')
direct=pool('stage15_results/confirmation/*_direct.csv')
historic=pool('stage14_results/main/*_direct.csv')
greeks=read(R/'greeks'/'records.csv')
assert len(fits)==118 and len(direct)==9 and len(greeks)==738
assert len({(r['group'],r['case'],r['d'],r['seed'],r['method']) for r in fits})==118
def subset(rs,**kw):return [r for r in rs if all(r[k]==str(v) for k,v in kw.items())]
def val(rs,k='relative_rms',fun=np.median):
    assert rs,k
    return float(fun([float(r[k]) for r in rs]))
def med(g,c,d,m,k='relative_rms'):return val(subset(fits,group=g,case=c,d=d,method=m),k)
def fmt(x):
    if x==0:return '$0$'
    a,e=f'{x:.2e}'.split('e')
    return f'${a}\\times10^{{{int(e)}}}$'
def dec(x,d=3):return f'{x:.{d}f}'
def integer(x):return str(int(round(x)))
def row(*a):return ' & '.join(map(str,a))+r' \\'
def dump(name,rows):
    (TAB/(name+'.tex')).write_text('% Automatically generated from saved Stage 15 data.\n'+'\n'.join(rows)+'\n')
# Verify exact full summary: independently aggregate from saved case CSV.
summary=read(R/'summary'/'medians.csv');aggs=0
for s in summary:
    rs=subset(fits,group=s['group'],case=s['case'],d=s['d'],method=s['method'])
    assert len(rs)==int(s['n'])
    for key in s:
        if key.endswith('_median') or key.endswith('_max'):
            col,stat=key.rsplit('_',1)
            if col not in rs[0]:continue
            x=val(rs,col,np.median if stat=='median' else np.max)
            assert np.isclose(x,float(s[key]),rtol=1e-12,atol=1e-15),(s,key,x)
            aggs+=1
cases=[('F4',8),('F5',8),('F5',50),('F5',100)]
methods=[('fixed_full','Full fixed'),('fixed_no5','Without order five'),('fixed_shallow','Single actions'),('fixed_source','Source only'),('fixed_payoff','Payoff only'),('fixed_noanchors','Without anchors'),('fixed_lean','Single actions, no anchors'),('fixed_transport','Fixed + transported tests')]
dump('ablation',[row(label,*[fmt(med('primary',c,d,m)) if subset(fits,group='primary',case=c,d=d,method=m) else '--' for c,d in cases]) for m,label in methods])
# Full baseline and transported comparison, every benchmark (regressions only fixed).
rows=[]
for g,c,d in [('regression','F1',1),('regression','F2',8),('regression','F3',8)]+[('primary',*cd) for cd in cases]:
    rs=subset(fits,group=g,case=c,d=d,method='fixed_full')
    tr=subset(fits,group=g,case=c,d=d,method='fixed_transport')
    rows.append(row(f'{c}, {d}D',len(rs),integer(val(rs,'rank')),fmt(val(rs)),fmt(val(rs,fun=np.max)),fmt(val(tr)) if tr else '--',fmt(val(tr,fun=np.max)) if tr else '--',fmt(val(rs,'reference_uncertainty'))))
dump('main',rows)
dump('regression',[row(c,d,fmt(med('regression',c,d,'fixed_full')),fmt(med('regression',c,d,'fixed_shallow')),fmt(med('regression',c,d,'fixed_lean'))) for c,d in [('F1',1),('F2',8),('F3',8)]])
dump('projection',[row(f'{c}, {d}D',fmt(med('primary',c,d,'fixed_full','projection_rms')),fmt(med('primary',c,d,'fixed_full','recovery_gap')),fmt(med('primary',c,d,'fixed_transport','recovery_gap')),fmt(med('primary',c,d,'fixed_lean','projection_rms'))) for c,d in cases])
confirm=[('fixed_full','Fixed'),('fixed_transport','Fixed + transport'),('adaptive_full','Adaptive'),('adaptive_transport','Adaptive + transport'),('fixed_lean','Lean')]
dump('confirmation',[row(l,integer(val(rs,'rank')),fmt(val(rs)),fmt(val(rs,fun=np.max)),fmt(val(rs,'narrow_relative_rms')),fmt(val(rs,'near_rms')),fmt(val(rs,'near_rms',np.max))) for m,l in confirm for rs in [subset(fits,group='confirmation',method=m)]])
dump('stress_primary',[row(f'{c}, {d}D',l,fmt(val(rs,'narrow_relative_rms')),fmt(val(rs,'near_rms')),fmt(val(rs,'near_rms',np.max)),fmt(val(rs,'lower_rms')),fmt(val(rs,'upper_rms'))) for c,d in cases for m,l in [('fixed_full','Fixed'),('fixed_transport','Transport')] for rs in [subset(fits,group='primary',case=c,d=d,method=m)]])
cost=[]
for m,l in confirm[:4]:
    rs=subset(fits,group='confirmation',method=m)
    cost.append(row(l,fmt(val(rs)),fmt(val(rs,fun=np.max)),dec(val(rs,'offline_seconds'),2),dec(val(rs,'online_seconds'),3),dec(val(rs,'total_seconds'),2)))
for p in (10,12,14):
    rs=subset(direct,method=f'direct_rqmc_{p}x4')
    cost.append(row(f'RQMC $2^{{{p}}}\\times4$',fmt(val(rs)),fmt(val(rs,fun=np.max)),'0',dec(val(rs,'online_seconds'),3),dec(val(rs,'total_seconds'),2)))
dump('cost',cost)
dump('direct_primary',[row(f'{c}, {d}D',label,fmt(val(rs)),fmt(val(rs,'reference_uncertainty')),fmt(med('primary',c,d,'fixed_transport'))) for c,d in cases for name,label in [('direct_24x96','GH/GL $24\\times96$') if c=='F4' else ('direct_rqmc_14x4','RQMC $2^{14}\\times4$')] for rs in [subset(historic,case=c,d=d,method=name)]])
rows=[]
for c,d in cases:
    for m,label in [('fixed_full','Fixed'),('fixed_no5','No order five'),('fixed_noanchors','No anchors'),('fixed_transport','Transport')]:
        rs=subset(greeks,case=c,d=d,method=m,law='fixed')
        if not rs:continue
        rows.append(row(f'{c}, {d}D',label,len(rs),fmt(val(rs,'delta_rms')),fmt(val(rs,'gamma_rms')),fmt(val(rs,'gamma_rms',np.max)),fmt(val(rs,'gamma_uncertainty'))))
dump('greeks',rows)
# Three seeds shown separately to prevent median-of-seed ambiguity.
rows=[]
for seed in (1245,1345,1445):
    for m,label in confirm:
        rs=subset(fits,group='confirmation',method=m,seed=seed)
        rows.append(row(seed,label,fmt(val(rs)),fmt(val(rs,'narrow_relative_rms')),fmt(val(rs,'near_rms')),fmt(val(rs,'reference_uncertainty')),dec(val(rs,'offline_seconds'),2)))
dump('fresh_seeds',rows)
# source diagnostics, actual ranks and raw dimensions
rows=[]
for g,c,d in [('regression','F1',1),('regression','F2',8),('regression','F3',8)]+[('primary',*cd) for cd in cases]:
    rs=subset(fits,group=g,case=c,d=d,method='fixed_full')
    rows.append(row(f'{c}, {d}D',integer(val(rs,'raw_columns_used')),integer(val(rs,'rank')),integer(val(rs,'payoff_actions')),integer(val(rs,'source_actions')),integer(val(rs,'asset_anchors'))))
dump('ranks',rows)
# Preserve all seed-specific primary fixed/transport comparisons in supplement.
rows=[]
for c,d in cases:
    for seed in (644,744,844):
        a=subset(fits,group='primary',case=c,d=d,seed=seed,method='fixed_full')
        b=subset(fits,group='primary',case=c,d=d,seed=seed,method='fixed_transport')
        rows.append(row(f'{c}, {d}D',seed,fmt(val(a)),fmt(val(b)),fmt(val(a,'narrow_relative_rms')),fmt(val(b,'narrow_relative_rms')),fmt(val(a,'reference_uncertainty'))))
dump('primary_seeds',rows)
# Reference uncertainty and time-only break-even values are independently checked.
for a in read(R/'summary'/'fresh_cost_pairs.csv'):
    off,on,dr=map(float,(a['brace_offline'],a['brace_online'],a['direct_online']))
    if dr>on: assert float(a['break_even_batches'])==math.ceil(off/(dr-on))
# Figures use vector PDF with direct data labels and no cosmetic clutter.
plt.rcParams.update({'font.size':10,'axes.labelsize':11,'axes.titlesize':11,'legend.fontsize':9,'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
colors=['#375a88','#2e7d68','#a95a22','#6d5598']
fig,ax=plt.subplots(1,2,figsize=(9.2,3.55),layout='constrained')
for k,(c,d) in enumerate(cases):
    a=subset(fits,group='primary',case=c,d=d,method='fixed_full')
    b=subset(fits,group='primary',case=c,d=d,method='fixed_transport')
    for j,z in enumerate((a,b)):
        x=k*3+j
        ax[0].bar(x,val(z,'projection_rms'),width=.72,color=colors[0],label='Projection' if k==0 and j==0 else None)
        ax[0].bar(x,val(z,'recovery_gap'),width=.72,alpha=.75,color=colors[2],label='Recovery gap' if k==0 and j==0 else None,bottom=0)
# Overlaying bars on log axes obscures projection; use non-overlapping markers instead.
ax[0].clear()
for k,(c,d) in enumerate(cases):
    for j,m in enumerate(('fixed_full','fixed_transport')):
        rs=subset(fits,group='primary',case=c,d=d,method=m)
        x=k*3+j
        ax[0].scatter(x,val(rs,'projection_rms'),s=38,marker='o',color=colors[0],label='Projection' if k==0 and j==0 else None,zorder=3)
        ax[0].scatter(x,val(rs,'recovery_gap'),s=43,marker='s',color=colors[2],label='Recovery gap' if k==0 and j==0 else None,zorder=3)
        ax[0].plot([x,x],[val(rs,'projection_rms'),val(rs,'recovery_gap')],color='#cccccc',zorder=1)
ax[0].set_xticks([k*3+.5 for k in range(4)],[f'{c}\n{d}D' for c,d in cases]);ax[0].set_yscale('log');ax[0].set_ylabel('Relative RMS');ax[0].set_title('(a) Fixed (left) vs transported (right)');ax[0].legend(loc='upper left')
for i,(m,l) in enumerate(confirm[:4]):
    for j,r in enumerate(subset(fits,group='confirmation',method=m)):
        ax[1].scatter(i+(.12*(j-1)),float(r['relative_rms']),color=colors[i],s=36)
    ax[1].plot([i-.24,i+.24],[med('confirmation','F5',100,m)]*2,color=colors[i],lw=2)
ax[1].set_xticks(range(4),['Fixed','Fixed +\ntransport','Adaptive','Adaptive +\ntransport']);ax[1].set_yscale('log');ax[1].set_ylabel('Relative RMS');ax[1].set_title('(b) Fresh F5, 100D: all three seeds')
for a in ax:a.grid(axis='y',which='major',alpha=.25)
fig.savefig(FIG/'recovery_diagnostics.pdf');plt.close(fig)
fig,ax=plt.subplots(1,2,figsize=(9.2,3.55),layout='constrained')
for i,(m,l) in enumerate(confirm[:4]):
    rs=subset(fits,group='confirmation',method=m)
    # Open symbols for individual seeds; solid for medians.
    for r in rs:ax[0].scatter(float(r['total_seconds']),float(r['relative_rms']),marker='o',facecolors='none',edgecolors=colors[i],s=34)
    ax[0].scatter(val(rs,'total_seconds'),val(rs),color=colors[i],s=62,label=l)
for p in (10,12,14):
    rs=subset(direct,method=f'direct_rqmc_{p}x4')
    for r in rs:ax[0].scatter(float(r['total_seconds']),float(r['relative_rms']),marker='^',facecolors='none',edgecolors='#333333',s=36)
    ax[0].scatter(val(rs,'total_seconds'),val(rs),color='#333333',marker='^',s=55,label='Direct RQMC' if p==10 else None)
    ax[0].annotate(f'$2^{{{p}}}\\!\\times4$',(val(rs,'total_seconds'),val(rs)),xytext=(0,6),textcoords='offset points',ha='center',fontsize=8)
ax[0].set_xscale('log');ax[0].set_yscale('log');ax[0].set_xlabel('One-batch total time (s)');ax[0].set_ylabel('Relative RMS');ax[0].set_title('(a) Accuracy vs complete workload');ax[0].legend(fontsize=8,loc='upper left',frameon=False)
b=np.arange(1,13)
for m,l,style,col in [('fixed_transport','Fixed + transport','-',colors[1]),('adaptive_transport','Adaptive + transport','-',colors[3])]:
    rs=subset(fits,group='confirmation',method=m);ax[1].plot(b,val(rs,'offline_seconds')+b*val(rs,'online_seconds'),style,color=col,label=l)
for p,style in ((12,'--'),(14,':')):
    rs=subset(direct,method=f'direct_rqmc_{p}x4');ax[1].plot(b,b*val(rs,'online_seconds'),style,color='#333333',label=f'Direct $2^{{{p}}}\\times4$')
ax[1].set_xlabel('Same-parameter batches');ax[1].set_ylabel('Illustrative cumulative seconds');ax[1].set_title('(b) Offline/online reuse model');ax[1].legend(fontsize=8,frameon=False,loc='upper left');ax[1].grid(alpha=.2)
fig.savefig(FIG/'cost_comparison.pdf');plt.close(fig)
# Component ablations shown as four aligned panels of paired price ratios.
fig,axs=plt.subplots(1,4,figsize=(10.8,4.4),sharey=True,layout='constrained')
sel=[(m,l) for m,l in methods if m!='fixed_full']
for ax,(c,d) in zip(axs,cases):
    for i,(m,l) in enumerate(sel):
        rs=subset(fits,group='primary',case=c,d=d,method=m)
        if not rs:continue
        y=[float(r['relative_rms'])/float(subset(fits,group='primary',case=c,d=d,method='fixed_full',seed=r['seed'])[0]['relative_rms']) for r in rs]
        ax.plot([min(y),max(y)],[i,i],color='#aaa',lw=1)
        ax.scatter(np.median(y),i,color=colors[1] if m=='fixed_transport' else colors[0],s=30,zorder=3)
    ax.axvline(1,color='#666',ls='--',lw=1);ax.set_xscale('log');ax.set_title(f'{c}, {d}D');ax.grid(axis='x',alpha=.2);ax.set_yticks(range(len(sel)),[l for _,l in sel]);ax.set_xlabel('Error ratio')
axs[0].invert_yaxis()
fig.savefig(FIG/'ablation_ratios.pdf');plt.close(fig)
v={'fits':len(fits),'fresh_direct_records':len(direct),'greek_records':len(greeks),'validated_aggregates':aggs,'tables':len(list(TAB.glob('*.tex'))),'figures':len(list(FIG.glob('*.pdf'))),'status':'passed'}
(ROOT/'stage16_results'/'evidence_audit.json').write_text(json.dumps(v,indent=2)+'\n')
print(json.dumps(v,indent=2))
