"""Serial BRACE-Finance F3 scaling study, using frozen archived predictions.

Example:
  python serial_dimension_scaling.py /path/to/BRACE-Finance /path/to/BRACE_Finance_F3_500D_validation --out dimension_results

This repeats only fitting and online evaluation, not numerical references.
It runs each case/seed serially, with one BLAS thread and a matched query
batch size (64 ordinary states x 9 times). No parameter is calibrated to
the archived prices. The replay check occurs after the timed operations.
"""
import argparse, csv, json, os, platform, sys, time
from pathlib import Path
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
import scipy
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('repository',type=Path)
p.add_argument('validation500',type=Path)
p.add_argument('--out',type=Path,required=True)
a=p.parse_args()
repo=a.repository.resolve(); validation500=a.validation500.resolve();out=a.out.resolve()
if (out/'scaling_records.csv').exists():p.error('output already exists')
out.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(repo/'research'/'legacy'))
os.chdir(repo/'research'/'legacy')
from compare_stage17 import fit,Model,TALL
from grouped7 import tensor,scalar_connected
from threadpoolctl import threadpool_info,threadpool_limits
# Distinct trial dimensions change the input problem, not the solver.
# Clear grouped coefficient caches before each fit to charge identical
# preprocessing semantics rather than reusing earlier trial tensors.
dims=[8,100,500];seeds=[31021,31031,31041]
archive=repo/'research'/'validation'/'stage20_results'/'records'
rows=[]
with threadpool_limits(limits=1):
    metadata=dict(platform=platform.platform(),python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,threadpools=threadpool_info(),dimensions=dims,seeds=seeds,query_states=64,query_times=TALL.tolist(),method='fixed sequential BRACE',note='Serial fit and online timings; cache reset per fit; excludes reference generation, comparison and diagnostic replay checks.')
    (out/'environment.json').write_text(json.dumps(metadata,indent=2))
    # Rotate trial order across seeds, to mitigate systematic warm-up effects.
    for s,seed in enumerate(seeds):
        for d in dims[s:]+dims[:s]:
            stem=f'F3_d{d}_{seed}_pred.npz'
            with np.load((validation500 if d==500 else archive)/stem) as f:
                x=f['x_fixed'][:64].copy()
                saved=f['fixed__march60'][:64].copy()
                np.testing.assert_array_equal(f['t'],TALL)
            assert x.shape==(64,d)
            P=Model('F3',d)
            tensor.cache_clear();scalar_connected.cache_clear()
            y,off,on=fit(P,seed,x,'fixed')
            np.testing.assert_allclose(y,saved,atol=2e-10,rtol=2e-9)
            np.testing.assert_allclose(y[:,0],P.payoff(x),atol=1e-12,rtol=1e-12)
            row=dict(dimension=d,seed=seed,states=64,times=len(TALL),setup_seconds=off,online_seconds=on,total_seconds=off+on,
                     max_replay_abs=float(np.max(abs(y-saved))))
            rows.append(row)
            print(row,flush=True)
            with (out/'scaling_records.csv').open('w') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
summary=[]
for d in dims:
    q=[r for r in rows if r['dimension']==d]
    summary.append(dict(dimension=d,seed_count=len(q),**{k+'_median':float(np.median([r[k] for r in q])) for k in ('setup_seconds','online_seconds','total_seconds')},**{k+'_max':float(np.max([r[k] for r in q])) for k in ('setup_seconds','online_seconds','total_seconds','max_replay_abs')}))
with (out/'scaling_summary.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
print('PASS: all nine serial fits reproduced archived prices.',flush=True)
