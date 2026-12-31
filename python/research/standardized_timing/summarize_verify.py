"""Verify complete paired timing archive and build manuscript-ready summaries."""
import argparse,csv
from pathlib import Path
from collections import defaultdict
import numpy as np
a=argparse.ArgumentParser(description=__doc__)
a.add_argument('results',type=Path)
a.add_argument('--out',type=Path,required=True)
q=a.parse_args(); r=q.results.resolve(); o=q.out.resolve();o.mkdir(parents=True,exist_ok=True)
rec=list(csv.DictReader((r/'records.csv').open()))
groups=defaultdict(list); trials=defaultdict(list)
base=[('F1',1),('F2',8),('F2',100),('F3',8),('F3',100),('F3',500),('F4',8),('F4',50),('F4',100),('F5',8)]
mapping={'F1':'F1','F2':'F2','F3':'F3','F4':'F5','F5':'F4'}
def expected(c,d):
    m={'BRACE fixed'}
    if c in ('F4','F5'):m.add('BRACE transported')
    if c in ('F1','F2'):m.add('Analytical')
    if c in ('F3','F4'):m.update(f'Conditional RQMC 2^{p} x 4' for p in (12,14))
    if c in ('F3','F4') and d==8:m.update(f'Polynomial PDE p={p}' for p in (3,4,5))
    if (c,d)==('F4',100) or c=='F5':
        m.update(f'{alg} 2^{p} x 4' for alg in ('MC','PCA_RQMC') for p in (10,12,14))
    if (c,d)==('F4',100):m.add('Conditional RQMC 2^10 x 4')
    if c=='F5':m.update(('GH/GL 12 x 48','GH/GL 24 x 96'))
    return m
def seeds(c):return {31021,31031,31041} if c in ('F1','F2','F3') else {644,744,844}
def rms(x):return np.sqrt(np.mean(np.square(x)))
for z in rec:
    c=z['benchmark'];d=int(z['dimension']);s=int(z['seed']);m=z['method']
    assert (c,d) in base and s in seeds(c) and m in expected(c,d)
    assert z['legacy_id']==mapping[c] and (z['states'],z['time_count'],z['queries'])==('64','5','320')
    assert np.isclose(float(z['setup_s'])+float(z['evaluation_s']),float(z['total_s']),rtol=1e-13,atol=1e-13)
    assert all(np.isfinite(float(z[k])) and float(z[k])>=0 for k in ('setup_s','evaluation_s','total_s','relative_rms','reference_uncertainty'))
    if m.startswith('BRACE'):assert z['max_replay_abs']!='' and float(z['max_replay_abs'])<=2e-6 and int(z['rank'])>0
    else:assert z['max_replay_abs']==''
    trials[c,d,s].append(z);groups[c,d,m].append(z)
assert set(trials)=={(c,d,s) for c,d in base for s in seeds(c)}
assert set(groups)=={(c,d,m) for c,d in base for m in expected(c,d)}
for (c,d,s),rows in trials.items():
    assert set(z['method'] for z in rows)==expected(c,d) and len(rows)==len(expected(c,d))
    with np.load(r/f'{c}_d{d}_{s}_prices.npz') as f:
        assert f['x'].shape==(64,d) and np.array_equal(f['t'],[.01,.05,.25,.5,1.])
        Y,U=f['Y'],f['U'];assert Y.shape==(64,5) and U.shape==Y.shape
        for z in rows:
            y=f[z['method']];assert y.shape==Y.shape and np.isfinite(y).all()
            assert np.isclose(rms(y-Y)/rms(Y),float(z['relative_rms']),rtol=1e-12,atol=1e-14)
            assert np.isclose(rms(U)/rms(Y),float(z['reference_uncertainty']),rtol=1e-12,atol=1e-14)
def meth_order(m):
    kinds=['BRACE fixed','BRACE transported','Analytical','Polynomial PDE','MC ','PCA_RQMC','Conditional RQMC','GH/GL']
    return next((i,m) for i,k in enumerate(kinds) if m.startswith(k))
summary=[]
for c,d in base:
    for m in sorted(expected(c,d),key=meth_order):
        rows=groups[c,d,m];assert {int(v['seed']) for v in rows}==seeds(c) and len(rows)==3
        def vec(k):return np.array([float(z[k]) for z in rows])
        assert len(set(z['rank'] for z in rows))==1
        line=dict(benchmark=c,dimension=d,method=m,n=3,queries=320,rank=int(rows[0]['rank']))
        for k in ('setup_s','evaluation_s','total_s','relative_rms','reference_uncertainty'):
            v=vec(k);line.update({k+'_median':np.median(v),k+'_min':min(v),k+'_max':max(v)})
        line['max_replay_abs']=max(float(z['max_replay_abs']) for z in rows) if m.startswith('BRACE') else ''
        summary.append(line)
with (o/'summary.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
def fnum(x):
    if x==0:return '0'
    if x<.001:return f'{x:.2e}'
    return f'{x:.3f}'
def err(x):
    if x==0:return '$0$'
    s,e=f'{x:.2e}'.split('e');return '$'+s+r'\times10^{'+str(int(e))+'}$'
def texnum(x):
    if x==0:return '$0$'
    if x<.001:return err(x)
    return f'{x:.3f}'
def meth_tex(m):
    if '2^' in m:
        p=int(m.split('2^')[1].split()[0]);lab=m.split('2^')[0].strip().replace('PCA_RQMC','PCA RQMC')
        return lab+' $2^{'+str(p)+r'}\times4$'
    if 'GH/GL' in m:return m.replace(' x ',r' $\times$ ')
    if 'p=' in m:return m.replace('p=',' $p=')+'$'
    return m
def table(filename,caption,label,heads,align,rows):
    src=[r'\begin{table}[!htbp]',r'\centering',r'\small',r'\caption{'+caption+'}',r'\label{'+label+'}',r'\begin{tabular}{@{}'+align+'@{}}',r'\toprule',' & '.join(heads)+r' \\',r'\midrule']
    for row in rows:src.append(' & '.join(row)+r' \\')
    src += [r'\bottomrule',r'\end{tabular}',r'\end{table}','']
    (o/filename).write_text('\n'.join(src))
brace=[s for s in summary if s['method'].startswith('BRACE')]
table('timing_all_benchmarks.tex','Standardized serial BRACE-Finance timings for the five benchmarks. Each dimension uses three independent seeds and 320 price queries per seed (64 states and five positive times). Times are elapsed wall-clock seconds; setup, evaluation, and per-trial total medians are taken separately.','tab:final_serial_all',['Case','$d$','Design','$R$','Setup (s)','Eval. (s)','Total (s)','Total range (s)'],'lrlrrrrr',
      [[s['benchmark'],str(s['dimension']),s['method'].replace('BRACE ',''),str(s['rank']),fnum(s['setup_s_median']),fnum(s['evaluation_s_median']),fnum(s['total_s_median']),f"{fnum(s['total_s_min'])}--{fnum(s['total_s_max'])}"] for s in brace])
for c in ('F1','F2','F3','F4','F5'):
    rows=[s for s in summary if s['benchmark']==c]
    uncert=', '.join(str(s['dimension'])+'D: '+err(s['reference_uncertainty_median']) for s in rows if s['method']=='BRACE fixed')
    table(f'timing_comparison_{c}.tex',f'Standardized timing and pricing discrepancy for {c}. Three matched seeds per dimension; 320 positive-time price queries per seed. Median relative RMS reference uncertainty ({uncert}). Finite numerical reference uncertainties are not error certificates.',f'tab:final_serial_{c}',['$d$','Method','Median RMS','Worst RMS','Setup (s)','Eval. (s)','Total (s)'],'rlccrrr',[[str(s['dimension']),meth_tex(s['method']),err(s['relative_rms_median']),err(s['relative_rms_max']),texnum(s['setup_s_median']),texnum(s['evaluation_s_median']),texnum(s['total_s_median'])] for s in rows])
lines=['# BRACE-Finance final serial timing study','','All prices evaluated on 64 archived, independent ordinary states at five positive times (0.01, 0.05, 0.25, 0.5, 1.0): 320 prices per trial.','Every method in a comparison uses identical states, times, model, and reference array. All BRACE fits were freshly recomputed without reference labels; their predictions were compared with the archived trajectories only after the timed operations.','The machine and software are documented in results/environment.json; the timing range includes variation over three independent seeds, not repeated identical inputs.','Model initialization, Python startup, reference generation, file writing, and error scoring are outside solver timers. Direct methods run without an offline fit; their precomputation is charged to evaluation.','',f'Validated {len(rec)} method/seed runs, {len(trials)} paired benchmark workloads, and {len(brace)} BRACE design/dimension groups.','','## Baseline and transported recovery','','| Case | d | Design | Rank | Setup (s) | Eval. (s) | Total (s) | Min–max total (s) | Median relative RMS |','|---|---:|---|---:|---:|---:|---:|---:|---:|']
for s in brace:
    lines.append(f"| {s['benchmark']} | {s['dimension']} | {s['method'].replace('BRACE ','')} | {s['rank']} | {fnum(s['setup_s_median'])} | {fnum(s['evaluation_s_median'])} | {fnum(s['total_s_median'])} | {fnum(s['total_s_min'])}–{fnum(s['total_s_max'])} | {s['relative_rms_median']:.2e} |")
for c in ('F1','F2','F3','F4','F5'):
    lines.extend(['',f'## Matched comparisons — {c}','','| d | Method | Median RMS | Worst RMS | Reference uncertainty (median) | Setup (s) | Eval. (s) | Total (s) |','|---:|---|---:|---:|---:|---:|---:|---:|'])
    for s in summary:
        if s['benchmark']!=c:continue
        lines.append(f"| {s['dimension']} | {s['method']} | {s['relative_rms_median']:.2e} | {s['relative_rms_max']:.2e} | {s['reference_uncertainty_median']:.2e} | {fnum(s['setup_s_median'])} | {fnum(s['evaluation_s_median'])} | {fnum(s['total_s_median'])} |")
lines+=['','## Interpretation','This study measures a warm-process, fixed-model price-only batch. All reported times are wall-clock seconds, not maturity years. No timings of the expensive reference generation are included. The results do not constitute an asymptotic complexity or speedup guarantee; timing varies with processor allocation and host load. The separate historical stability, temporal refinement and repeated-query experiments use their original workload and are not replaced by these tables. Absolute accuracy comparisons below the reference uncertainty should be treated cautiously.','']
(o/'timing_report.md').write_text('\n'.join(lines))
msg=f'PASS: {len(rec)} rows, {len(trials)} complete paired workloads, {len(summary)} comparison groups; all numerical metrics recomputed from saved arrays; all BRACE replays passed.'
(o/'verification.txt').write_text(msg+'\n');print(msg)
