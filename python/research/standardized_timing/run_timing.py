"""Final serial BRACE-Finance pricing workload, using the manuscript numbering.
Run: python run_timing.py /path/to/BRACE-Finance --out /path/to/new-results
No reference prices enter any fitting, timing or method selection.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import argparse,csv,json,platform,sys,time,hashlib,math
from pathlib import Path
import numpy as np
import scipy
from threadpoolctl import threadpool_limits,threadpool_info
PARSER=argparse.ArgumentParser(description=__doc__)
PARSER.add_argument('repository',type=Path)
PARSER.add_argument('--out',type=Path,required=True)
a=PARSER.parse_args()
repo=a.repository.resolve(); out=a.out.resolve()
out.mkdir(parents=True,exist_ok=True)
if (out/'records.csv').exists(): PARSER.error('results already exist; use a new output directory')
sys.path[:0]=[str(repo/'research'/'legacy'),str(repo/'research'/'comparisons')]
os.chdir(repo/'research'/'legacy')
from experiment22 import brace_fit,poly_fit
from models import Model,sobol_normal
from grouped7 import tensor,scalar_connected
from references import geometric_call
from collective7 import conditional_collective
from max8 import maximum_local_quadrature
PUBLIC_TO_LEGACY={'F1':'F1','F2':'F2','F3':'F3','F4':'F5','F5':'F4'}
TIME=np.array([.01,.05,.25,.5,1.])
CASES=[('F1',1),('F2',8),('F2',100),('F3',8),('F3',100),('F3',500),('F4',8),('F4',50),('F4',100),('F5',8)]
BASESEEDS=(31021,31031,31041); HARDSEEDS=(644,744,844)
def seeds(case):return BASESEEDS if case in ('F1','F2','F3') else HARDSEEDS
def file_paths(c,d,seed):
    lc=PUBLIC_TO_LEGACY[c]; stem=f'{lc}_d{d}_{seed}'
    if c in ('F1','F2','F3'):
        folder=repo/'research'/'numerical_analysis'/'validation500' if d==500 else repo/'research'/'validation'/'stage20_results'/'records'
        return folder/(stem+'_pred.npz'),folder/(stem+'_reference.npz'),{'fixed':'fixed__march60'}
    else:
        return (repo/'research'/'legacy'/'stage15_results'/'primary'/(stem+'_pred.npz'),
                repo/'research'/'legacy'/'stage14_results'/'main'/(stem+'_reference.npz'),
                {'fixed':'fixed__fixed_full','transport':'fixed__fixed_transport'})
def elapsed(fn):
    t=time.perf_counter(); v=fn(); return v,time.perf_counter()-t
def mc_pca(P,x,power,seed,algorithm):
    n=2**power; F=P.gaussian_factor(); s=np.exp(x); vals=[]
    for t in TIME:
        h=[]; disc=np.exp(-P.r*t)
        cv=s@(P.signed_w*np.exp(-P.div*t)) if P.case=='F5' else None
        for rep in range(4):
            Z=sobol_normal(P.d,n,seed+rep) if algorithm=='PCA_RQMC' else np.random.default_rng(seed+rep).standard_normal((n,P.d))
            A=np.exp(t*P.b+np.sqrt(t)*(Z@F.T))
            if P.case=='F5':
                lin=s@(A*P.signed_w).T
                y=disc*np.maximum(lin-P.strike,0)-.5*(disc*lin-cv[:,None])
            else:
                y=disc*np.maximum(np.max(s[:,None,:]*A[None,:,:],axis=-1)-P.strike,0)
            h.append(y.mean(1))
        vals.append(np.mean(h,axis=0))
    return np.column_stack(vals)
def fit_run(P,seed,x,mode):
    tensor.cache_clear();scalar_connected.cache_clear()
    (fn,rank),off=elapsed(lambda:brace_fit(P,seed,mode))
    y,on=elapsed(lambda:fn(x,TIME)); return y,off,on,rank
def polynomial_run(P,seed,x,degree):
    (fn,rank),off=elapsed(lambda:poly_fit(P,seed,degree))
    y,on=elapsed(lambda:fn(x,TIME)); return y,off,on,rank
def direct_run(fn):
    y,on=elapsed(fn); return y,0.,on,0
def hw():
    try:cpu=next(x.split(':',1)[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name'))
    except Exception:cpu='not exposed'
    try:mem=next(x.split(':',1)[1].strip() for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemTotal:'))
    except Exception:mem='not exposed'
    out={'cpu_model':cpu,'logical_processors_available':len(os.sched_getaffinity(0)),'system_memory':mem,'platform':platform.platform(),'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'threadpools':threadpool_info(),'timer':'time.perf_counter (elapsed wall time)','states':64,'times':TIME.tolist(),'query_count':320,'seeds_standard':BASESEEDS,'seeds_spread_max':HARDSEEDS,'reference_policy':'archived independent references subset; no reference generation or scoring timed','model_initialization':'shared model parameters constructed before method timing; input data already in memory','cache_policy':'grouped tensor and scalar connected caches cleared before every BRACE fit; one numerical warm-up before study','comparison_policies':'matched states and times; direct pricing has no offline fit; numerical quadrature and simulation discrepancy measured against archived reference; no certification of independent reference accuracy','notes':'Comparisons performed sequentially in one Python process. The OS scheduler and shared-host load are not controlled.'}
    return out
def dump_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def rms(z):return float(np.sqrt(np.mean(np.square(z))))
records=[]
with threadpool_limits(limits=1):
    # Tiny numerical warm-up only; not a benchmark-specific fit.
    np.ones((16,16))@np.ones((16,16));sobol_normal(8,32,1789999)
    environment=hw()
    assert all(t['num_threads']==1 for t in environment['threadpools'] if t['user_api']=='blas')
    (out/'environment.json').write_text(json.dumps(environment,indent=2))
    print(json.dumps({k:environment[k] for k in ('cpu_model','logical_processors_available','system_memory','python','numpy','scipy','states','times')},indent=2),flush=True)
    # Round-robin seed cohorts; rotate dimension order to mitigate drift.
    for sj in range(3):
      for c,d in CASES[sj:]+CASES[:sj]:
        seed=seeds(c)[sj]; pred_path,ref_path,keys=file_paths(c,d,seed)
        with np.load(pred_path) as f:
            x=f['x_fixed'][:64].copy(); all_t=f['t'].copy()
        ti=[int(np.flatnonzero(np.isclose(all_t,t,atol=1e-12,rtol=0))[0]) for t in TIME]
        assert x.shape==(64,d)
        P=Model(PUBLIC_TO_LEGACY[c],d)
        specs=[('BRACE fixed',lambda:fit_run(P,seed,x,'fixed'))]
        if c in ('F4','F5'):
            specs.append(('BRACE transported',lambda:fit_run(P,seed,x,'transport')))
        if c in ('F1','F2'):
            specs.append(('Analytical',lambda:direct_run(lambda:np.column_stack([geometric_call(P,x,t) for t in TIME]))))
        if c in ('F3','F4'):
            for p in (12,14):
                specs.append((f'Conditional RQMC 2^{p} x 4',lambda p=p:direct_run(lambda:np.column_stack([conditional_collective(P,x,t,2**p,4,seed+1781000+100*i)[0] for i,t in enumerate(TIME)]))))
        if c in ('F3','F4') and d==8:
            for p in (3,4,5):
                specs.append((f'Polynomial PDE p={p}',lambda p=p:polynomial_run(P,seed,x,p)))
        if (c=='F4' and d==100) or c=='F5':
            for p in (10,12,14):
                for alg in ('MC','PCA_RQMC'):
                    specs.append((f'{alg} 2^{p} x 4',lambda p=p,alg=alg:direct_run(lambda:mc_pca(P,x,p,seed+1780000,alg))))
        if c=='F4' and d==100:
            specs.append(('Conditional RQMC 2^10 x 4',lambda:direct_run(lambda:np.column_stack([conditional_collective(P,x,t,2**10,4,seed+1781000+100*i)[0] for i,t in enumerate(TIME)]))))
        if c=='F5':
            for nz,ny in ((12,48),(24,96)):
                specs.append((f'GH/GL {nz} x {ny}',lambda nz=nz,ny=ny:direct_run(lambda:np.column_stack([maximum_local_quadrature(P,x,t,nz,ny) for t in TIME]))))
        # Rotate method order too; each method pays its own preprocessing.
        n=len(specs); shift=(sj*3)%n; specs=specs[shift:]+specs[:shift]
        outputs={}
        for name,fn in specs:
            y,off,on,rank=fn()
            assert y.shape==(64,5) and np.isfinite(y).all() and off>=0 and on>=0
            outputs[name]=(y,off,on,rank)
            print(f'{c:2} {d:3} {seed:5} {name:29} {off+on:8.3f} s',flush=True)
        # Only now access archived predictions and reference arrays.
        with np.load(ref_path) as f:
            assert np.array_equal(f['t'],all_t)
            Y=f['fixed_Y'][:64,ti]; U=f['fixed_U'][:64,ti]
        den=rms(Y); assert den>0
        with np.load(pred_path) as f:
            assert np.array_equal(f['x_fixed'][:64],x)
            for name,(y,off,on,rank) in outputs.items():
                replay=''
                if name.startswith('BRACE'):
                    kind='transport' if name.endswith('transported') else 'fixed'
                    archived=f[keys[kind]][:64,ti]
                    np.testing.assert_allclose(y,archived,atol=2e-7,rtol=2e-6)
                    replay=float(np.max(np.abs(y-archived)))
                records.append(dict(benchmark=c,legacy_id=PUBLIC_TO_LEGACY[c],dimension=d,seed=seed,method=name,states=64,time_count=5,queries=320,rank=rank,setup_s=off,evaluation_s=on,total_s=off+on,relative_rms=rms(y-Y)/den,reference_uncertainty=rms(U)/den,max_replay_abs=replay))
        np.savez_compressed(out/f'{c}_d{d}_{seed}_prices.npz',x=x,t=TIME,Y=Y,U=U,**{k:v[0] for k,v in outputs.items()})
        dump_csv(out/'records.csv',records)
        print(f'Completed paired workload {c} {d} {seed}; archived BRACE predictions reproduced.',flush=True)
    print(f'PASS: {len(records)} method/seed runs finished.',flush=True)
