"""Deterministic tables and figure from saved Stage15 outcomes."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import csv,json
from pathlib import Path
from collections import defaultdict
import numpy as np
from run_stage6 import write_csv
ROOT=Path('stage15_results');OUT=ROOT/'summary';OUT.mkdir(exist_ok=True)
def read(p):return list(csv.DictReader(p.open()))
def med(rows,key):return float(np.median([float(r[key]) for r in rows]))
def maximum(rows,key):return max(float(r[key]) for r in rows)
def main():
 rows=[];direct=[]
 for group in ('primary','regression','confirmation'):
    for p in sorted((ROOT/group).glob('*_records.csv')):rows.extend(read(p))
    for p in sorted((ROOT/group).glob('*_direct.csv')):direct.extend(read(p))
 keys=('group','case','d','method');by=defaultdict(list)
 for r in rows:by[tuple(r[k] for k in keys)].append(r)
 cols=['rank','relative_rms','near_rms','narrow_relative_rms','projection_rms','recovery_gap','narrow_projection_rms','narrow_recovery_gap','residual_rms','reference_uncertainty','lower_rms','upper_rms','offline_seconds','online_seconds','total_seconds']
 summaries=[]
 for id,rs in sorted(by.items()):
    a=dict(zip(keys,id));a['n']=len(rs)
    for col in cols:a.update({col+'_median':med(rs,col),col+'_max':maximum(rs,col)})
    summaries.append(a)
 write_csv(OUT/'all_fits.csv',rows);write_csv(OUT/'medians.csv',summaries)
 full={(r['group'],r['case'],r['d'],r['seed']):r for r in rows if r['method']=='fixed_full'}
 pairs=[]
 for r in rows:
    if r['method']=='fixed_full':continue
    b=full[tuple(r[k] for k in ('group','case','d','seed'))]
    pairs.append({**{k:r[k] for k in ('group','case','d','seed','method')},**{k+'_ratio':float(r[k])/max(float(b[k]),1e-300) for k in ('relative_rms','near_rms','narrow_relative_rms','projection_rms','recovery_gap','offline_seconds','online_seconds')},'rank':r['rank']})
 write_csv(OUT/'paired.csv',pairs)
 pb=defaultdict(list)
 for r in pairs:pb[tuple(r[k] for k in keys)].append(r)
 write_csv(OUT/'paired_medians.csv',[dict(zip(keys,id),n=len(rs),**{k+'_median':med(rs,k) for k in ('relative_rms_ratio','narrow_relative_rms_ratio','projection_rms_ratio','recovery_gap_ratio','offline_seconds_ratio')},price_wins=sum(float(r['relative_rms_ratio'])<1 for r in rs),worst_price_ratio=maximum(rs,'relative_rms_ratio')) for id,rs in sorted(pb.items())])
 # Archived direct accuracy is exactly matched but elapsed times are historical.
 hist=[]
 for group in ('main','regression'):
    for p in sorted((Path('stage14_results')/group).glob('*_direct.csv')):
        for r in read(p):hist.append(dict(group='primary' if group=='main' else 'regression',timing='archive_Stage14',**{k:v for k,v in r.items() if k not in ('group','timing')}))
 for r in direct:r['timing']='new_same_trial'
 ds=defaultdict(list)
 for r in hist+direct:ds[tuple(r[k] for k in ('group','case','d','method','timing'))].append(r)
 write_csv(OUT/'direct_medians.csv',[dict(zip(('group','case','d','method','timing'),id),n=len(rs),**{k+'_median':med(rs,k) for k in ('relative_rms','reference_uncertainty','online_seconds','total_seconds')},relative_rms_max=maximum(rs,'relative_rms')) for id,rs in sorted(ds.items())])
 # Fresh, matched, hypothetical repeated batches of same size/time grid.
 cost=[]
 for r in rows:
    if r['group']!='confirmation':continue
    for d in direct:
        if d['seed']!=r['seed']:continue
        a,b=float(r['offline_seconds']),float(r['online_seconds']);c=float(d['online_seconds'])
        cost.append(dict(seed=r['seed'],method=r['method'],direct=d['method'],brace_error=r['relative_rms'],direct_error=d['relative_rms'],
         brace_offline=a,brace_online=b,direct_online=c,one_batch_brace=a+b,break_even_batches=np.ceil(a/(c-b)) if c>b else 'none',
         brace_at_least_as_accurate=float(r['relative_rms'])<=float(d['relative_rms'])))
 write_csv(OUT/'fresh_cost_pairs.csv',cost)
 gr=read(ROOT/'greeks'/'records.csv');gb=defaultdict(list)
 for r in gr:gb[tuple(r[k] for k in ('case','d','law','method'))].append(r)
 write_csv(OUT/'greek_medians.csv',[dict(zip(('case','d','law','method'),id),n=len(rs),**{k+'_median':med(rs,k) for k in ('delta_rms','gamma_rms','delta_uncertainty','gamma_uncertainty')},gamma_rms_max=maximum(rs,'gamma_rms')) for id,rs in sorted(gb.items())])
 # Plot logarithmic paired medians, not means across incomparable benchmarks.
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 methods=['fixed_full','fixed_no5','fixed_shallow','fixed_source','fixed_payoff','fixed_noanchors','fixed_lean','fixed_transport']
 labels=['Full','No fifth order','First actions','Source only','Payoff only','No anchors','Lean','Transport test']
 fig,axs=plt.subplots(2,2,figsize=(12,7),constrained_layout=True)
 for ax,(ca,d) in zip(axs.flat,[('F4','8'),('F5','8'),('F5','50'),('F5','100')]):
    for i,m in enumerate(methods):
        rs=by.get(('primary',ca,d,m),[])
        if not rs:continue
        y=[float(r['relative_rms']) for r in rs];ax.plot([i,i],[min(y),max(y)],color='#9aa5b1',lw=2);ax.scatter(i,np.median(y),c='#315a8a' if m!='fixed_transport' else '#cb7226',zorder=3)
    ax.set_yscale('log');ax.set_title(f'{ca}, d={d}');ax.set_xticks(range(len(labels)),labels,rotation=35,ha='right');ax.set_ylabel('Relative RMS price error');ax.grid(axis='y',alpha=.25)
 fig.suptitle('Stage 15 paired ablation: median and range (three archived test seeds)')
 fig.savefig(OUT/'ablation.png',dpi=180);plt.close(fig)
 fig,axs=plt.subplots(1,2,figsize=(10,4.5),constrained_layout=True)
 ms=['fixed_full','fixed_transport','adaptive_full','adaptive_transport','fixed_lean'];names=['Fixed','Fixed + transport','Adaptive','Adaptive + transport','Lean']
 for i,m in enumerate(ms):
    rs=by[('confirmation','F5','100',m)]
    for ax,col in zip(axs,['relative_rms','narrow_relative_rms']):
        y=[float(r[col]) for r in rs];ax.plot([i,i],[min(y),max(y)],color='#9aa5b1',lw=2);ax.scatter(i,np.median(y),c='#cb7226' if m=='fixed_transport' else '#315a8a')
 for ax,title in zip(axs,['Fixed law','Narrow law']):
    ax.set_yscale('log');ax.set_title(title);ax.set_xticks(range(5),names,rotation=35,ha='right');ax.set_ylabel('Relative RMS price error');ax.grid(axis='y',alpha=.25)
 fig.suptitle('Independent 100D confirmation: median and range (three fresh seeds)')
 fig.savefig(OUT/'confirmation.png',dpi=180);plt.close(fig)
 print(f'{len(rows)} fits, {len(gr)} Greek error records, {len(direct)} fresh direct comparisons')
if __name__=='__main__':main()
