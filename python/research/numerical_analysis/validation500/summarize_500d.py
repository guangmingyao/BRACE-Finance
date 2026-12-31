"""Create a manuscript-compatible summary of F3 8D/100D/500D."""
import argparse,csv,statistics as st
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('repository',type=Path);p.add_argument('--records',type=Path,default=Path(__file__).resolve().parent)
a=p.parse_args();out=a.records;archive=a.repository/'research/validation/stage20_results/records'
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
rows=[]
for d in (8,100,500):
    for seed in (31021,31031,31041):
        if d==500:
            rr=[r for r in read(out/'reused_metrics_p16.csv') if int(r['seed'])==seed and r['method']=='march60']
            f=next(r for r in rr if r['law']=='fixed')
            n=next(r for r in rr if r['law']=='narrow')
            row=dict(f,narrow_relative_rms=n['relative_rms'])
        else:
            row=next(r for r in read(archive/f'F3_d{d}_{seed}_records.csv') if r['method']=='march60')
        rows.append(dict(dimension=d,seed=seed,rank=int(row['rank']),**{k:float(row[k]) for k in ('relative_rms','projection_rms','recovery_gap','narrow_relative_rms','reference_uncertainty')}))
with (out/'comparison_by_seed.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
summary=[]
for d in (8,100,500):
    q=[r for r in rows if r['dimension']==d]
    summary.append(dict(dimension=d,seeds=len(q),rank=q[0]['rank'],median_rms=st.median(r['relative_rms'] for r in q),worst_rms=max(r['relative_rms'] for r in q),**{k:st.median(r[k] for r in q) for k in ('projection_rms','recovery_gap','narrow_relative_rms','reference_uncertainty')}))
with (out/'comparison_summary.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
for r in summary:print(r)
