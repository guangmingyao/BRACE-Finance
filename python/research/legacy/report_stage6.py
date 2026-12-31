"""Generate paired multi-seed statistics and accuracy-cost figures from final CSV.
No tuning, exclusion, or cherry picking by the report; all rows remain in CSV."""
import argparse,csv
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def write(p,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def numbers(rows,k):
    return np.array([float(r[k]) for r in rows if r.get(k) not in (None,'')])
def median(rows,k):
    a=numbers(rows,k);return float(np.median(a)) if len(a) else np.nan
def summarize(rows):
    groups=defaultdict(list)
    for row in rows:groups[row['case'],row['method']].append(row)
    summary=[]
    cols=['rank','relative_rms','projection_rms','recovery_gap','near_rms','maturity_rms',
          'residual_rms','negative_fraction','reference_uncertainty','offline_seconds','online_seconds',
          'total_seconds','raw_train_bytes','space_time_unknowns']
    for (case,method),rr in groups.items():
        row=dict(case=case,method=method,seeds=len(rr),seed_list=' '.join(r['seed'] for r in rr))
        for k in cols:row['median_'+k]=median(rr,k)
        for k in ('relative_rms','total_seconds'):
            a=numbers(rr,k);row['min_'+k]=a.min();row['max_'+k]=a.max()
        summary.append(row)
    return summary

def main():
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,default=Path('stage6_results/main'));p.add_argument('--output',type=Path,default=Path('stage6_results/summary'));p.add_argument('--extra',type=Path,default=None);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    rows=read(a.input/'records.csv')
    if a.extra:rows+=read(a.extra/'records.csv')
    summary=summarize(rows);write(a.output/'medians.csv',summary)
    by={(r['case'],r['seed'],r['method']):r for r in rows}
    paired=[]
    for r in rows:
        if r['method']=='stage5':continue
        base=by.get((r['case'],r['seed'],'stage5'))
        if base is None:continue
        p0=float(base['relative_rms']);p1=float(r['relative_rms'])
        paired.append(dict(case=r['case'],seed=r['seed'],method=r['method'],
            stage5_rms=p0,method_rms=p1,price_improvement_factor=p0/max(p1,1e-300),
            cost_ratio=float(r['total_seconds'])/float(base['total_seconds']),
            projection_improvement_factor=(float(base['projection_rms'])/max(float(r['projection_rms']),1e-300) if r.get('projection_rms') else np.nan)))
    write(a.output/'paired_gains.csv',paired)
    groups=defaultdict(list)
    for r in paired:groups[r['case'],r['method']].append(r)
    wins=[]
    for (case,method),rr in groups.items():
        g=np.array([r['price_improvement_factor'] for r in rr]);c=np.array([r['cost_ratio'] for r in rr])
        wins.append(dict(case=case,method=method,seeds=len(g),wins=int((g>1).sum()),min_gain=g.min(),median_gain=np.median(g),max_gain=g.max(),median_cost_ratio=np.median(c)))
    write(a.output/'paired_summary.csv',wins)
    # Each shift/power pair across seeds; keep raw diagnostics in main.
    sh=defaultdict(list)
    for r in read(a.input/'shift_defects.csv'):sh[r['case'],r['shift'],r['power']].append(r)
    sm=[]
    for (case,sigma,power),rr in sh.items():
        sm.append(dict(case=case,shift=sigma,power=power,seeds=len(rr),
            median_train_defect=median(rr,'train_defect'),
            median_validation_defect=median(rr,'validation_defect'),
            max_validation_defect=max(numbers(rr,'validation_defect'))))
    write(a.output/'shift_medians.csv',sm)
    # Per-time diagnostics from independent predictions, not fitting data.
    times=[]
    for path in sorted(a.input.glob('F*_d*_*.npz'))+(sorted(a.extra.glob('F*_d*_*.npz')) if a.extra else []):
        case,ds,seed=path.stem.split('_')
        with np.load(path) as f:
            y=f['Y'];u=f['U'];t=f['t'];den=np.sqrt(np.mean(y*y,axis=0))
            for meth in f.files:
                if meth in ('x','t','Y','U'):continue
                er=np.sqrt(np.mean((f[meth]-y)**2,axis=0))
                for j,tm in enumerate(t):
                    times.append(dict(case=case,d=ds[1:],seed=seed,method=meth,tau=tm,absolute_rms=er[j],
                        relative_rms=er[j]/max(den[j],1e-300),
                        reference_uncertainty=np.sqrt(np.mean(u[:,j]**2))/max(den[j],1e-300)))
    write(a.output/'per_time_errors.csv',times)
    # Accuracy-cost plot: all alternatives; annotate selected PDE forms and direct budgets.
    colors={'stage5':'#687383','local_payoff':'#9ca3af','generic_polynomial':'#c0c0c0',
            'enriched_matched':'#d17739','enriched_full':'#ca591a','shifted_only':'#216b93',
            'hybrid_matched':'#479277','hybrid_full':'#177452','hybrid_dyadic':'#923d75'}
    chosen=['stage5','enriched_matched','enriched_full','shifted_only','hybrid_full']
    labels={'stage5':'Stage 5','enriched_matched':'Enriched, matched','enriched_full':'Enriched, expanded',
            'shifted_only':'Shifted only','hybrid_full':'Hybrid, expanded'}
    fig,axes=plt.subplots(2,2,figsize=(12,9),layout='constrained')
    for i,case in enumerate(('F4','F5')):
        rr=[r for r in summary if r['case']==case]
        ax=axes[i,0]
        seen=set()
        # Unselected ablations first, then named curves and points.
        for r in sorted(rr,key=lambda r:r['method'] in chosen):
            m=r['method'];x=r['median_total_seconds'];y=r['median_relative_rms']
            if m.startswith('RQMC'):
                label='RQMC budgets';col='#8c48ad';mark='^';size=38
            elif m.startswith('conditional_'):
                label='Conditional budgets';col='#a23d77';mark='D';size=35
            elif m in chosen:
                label=labels[m];col=colors[m];mark='o';size=55
            else:
                label='Other PDE ablations';col='#a7b0bd';mark='.';size=30
            ax.scatter(x,y,c=col,marker=mark,s=size,label=label if label not in seen else None)
            seen.add(label)
        ax.legend(fontsize=7,ncol=2,loc='upper right' if case=='F5' else 'upper center',framealpha=.95)
        ax.set(xscale='log',yscale='log',xlabel='End-to-end seconds (median)',ylabel='Relative RMS',title=f'{case}: accuracy vs cost')
        ax.grid(alpha=.2,which='both')
        ax=axes[i,1]
        sel=[next(r for r in rr if r['method']==m) for m in chosen if any(r['method']==m for r in rr)]
        xx=np.arange(len(sel));wid=.25
        for j,(key,label,col) in enumerate([('projection_rms','Projection','#6d98ba'),('recovery_gap','Recovery gap','#e5a051'),('relative_rms','PDE total','#234c64')]):
            ax.bar(xx+(j-1)*wid,[r['median_'+key] for r in sel],wid,label=label,color=col)
        unc=sel[0]['median_reference_uncertainty']
        if unc>min(r['median_projection_rms'] for r in sel)/100:
            ax.axhline(unc,color='gray',linestyle=':',label='Ref. uncertainty')
        # Reference discrepancy below plotted range is reported in CSV.
        ax.set_yscale('log');ax.set_xticks(xx,[labels[r['method']] for r in sel],rotation=20,ha='right',fontsize=8)
        ax.set(ylabel='Relative RMS',title=f'{case}: projection vs recovery')
        ax.legend(fontsize=8);ax.grid(axis='y',alpha=.2)
    fig.suptitle('BRACE Finance Stage 6 | matched seeds and reference grid',fontsize=15)
    fig.savefig(a.output/'stage6_accuracy_cost.pdf');fig.savefig(a.output/'stage6_accuracy_cost.png',dpi=180);plt.close(fig)
    print('Wrote',a.output)
if __name__=='__main__':main()
