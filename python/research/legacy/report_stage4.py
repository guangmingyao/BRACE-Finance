"""Regenerate tables/figures from actual archived stage-4 fits."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path('results');out=R/'summary';out.mkdir(exist_ok=True)
cases=('F1','F2','F3','F4','F5')
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def rows(folder,bank,cap,method='direct'):
    return [q for q in read(R/folder/'records.csv') if q['bank']==bank and int(q['rank_cap'])==cap and q['method']==method]
def key(q):return q['case'],int(q['seed'])
old={q['case']:float(q['payoff_rms']) for q in read(Path('reference_archive/stage1_comparison.csv'))}
selected={}
for q in rows('time64','union',32)+rows('seedcheck','union',32):
    if q['case'] in ('F1','F2'):selected[key(q)]=q.copy()
for q in rows('moments','moment-union',64)+rows('moments_seeds','moment-union',64)+rows('switch_factor','switch-factor',64)+rows('switch_seeds','switch-factor',64):
    selected[key(q)]=q.copy()
# Recompute only error and reference SE of seed-42 F3/F5 from refined, independent prices.
for q in read(R/'reference_refined/records.csv'):
    if q['method']=='moment-union_direct_64':
        sel=selected[(q['case'],42)]
        sel['relative_rms']=q['relative_rms'];sel['reference_uncertainty']=q['reference_uncertainty'];sel['reference_kind']='conditional RQMC (revalidated)'
        # Keep diagnostic projection and residual in original run record rather than mixing references.
        sel['projection_rms']='';sel['recovery_gap_rms']=''
        for j in ('tau001_relative_rms','tau1_relative_rms','near_kink_rms'):sel[j]=''
summ=[]
for c in cases:
    vals=[float(selected[(c,s)]['relative_rms']) for s in (42,142,242)]
    q=selected[(c,42)]
    summ.append(dict(case=c,d=q['d'],selected_bank=q['bank'],rank_cap=q['rank_cap'],seed42_actual_rank=q['rank'],
                     previous_payoff_seed42=old[c],seed42=vals[0],seed142=vals[1],seed242=vals[2],median=float(np.median(vals)),
                     min=min(vals),max=max(vals),seed42_gain=old[c]/vals[0],max_reference_uncertainty=max(float(selected[(c,s)]['reference_uncertainty']) for s in (42,142,242)),
                     seed42_total_seconds=q['total_seconds'],seed42_negative_fraction=q['negative_fraction']))
with (out/'selected_3_seeds.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(summ[0]));w.writeheader();w.writerows(summ)
# Stage-4 main fixed controls and temporal refinement. Selected best bank
# was chosen after observing the exploratory pilot, not a ranking theorem.
primary={q['case']:q for q in rows('primary','union',32)}
time64={q['case']:q for q in rows('time64','union',32)}
fig,ax=plt.subplots(1,3,figsize=(12,3.8),layout='constrained')
x=np.arange(5);w=.24
ax[0].bar(x-w,[old[c] for c in cases],w,label='Stage 3 payoff',color='#9b804b')
ax[0].bar(x,[float(primary[c]['relative_rms']) for c in cases],w,label='Local union, 16 slabs',color='#5677a4')
ax[0].bar(x+w,[float(time64[c]['relative_rms']) for c in cases],w,label='Local union, 64 slabs',color='#26827d')
ax[0].set(yscale='log',xticks=x,xticklabels=cases,ylabel='Relative RMS error',title='(a) Controlled time refinement');ax[0].legend(fontsize=7);ax[0].grid(axis='y',alpha=.25)
for i,q in enumerate(summ):
    v=np.array([q['seed42'],q['seed142'],q['seed242']])
    ax[1].scatter(i+np.array([-.1,0,.1]),v,color='#5376a1',s=24)
    ax[1].plot([i-.2,i+.2],[q['median']]*2,linewidth=2,color='#bc6f3c')
ax[1].set(yscale='log',xticks=x,xticklabels=cases,title='(b) Selected features, 3 seeds');ax[1].grid(axis='y',alpha=.25)
d16={q['case']:q for q in rows('d16_moments','moment-union',64)+[q for q in rows('d16','union',32) if q['case']=='F2']}
for c,j in zip(('F2','F3','F5'),range(3)):
    a=float(selected[(c,42)]['relative_rms']);b=float(d16[c]['relative_rms'])
    ax[2].plot([8,16],[a,b],'o-',label=c)
ax[2].set(yscale='log',xticks=[8,16],xlabel='Spatial dimension',title='(c) Limited dimension pilot');ax[2].grid(alpha=.25);ax[2].legend()
fig.savefig(out/'stage4_summary.pdf');fig.savefig(out/'stage4_summary.png',dpi=180);plt.close(fig)
print('Saved',out/'selected_3_seeds.csv')
