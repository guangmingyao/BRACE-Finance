"""Frozen comparison: generic polynomial working bank; original BRACE
enrichment; no reference information in fitting. Run from package root."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import argparse,csv,json,time,platform
from pathlib import Path
import numpy as np
import scipy
from scipy import linalg as la
from models import Model,states,TIMES,CASES,CORRELATIONS
from references import reference_grid,rqmc
from baseline import bank,recover
from paper1_core import shifted,svd_basis

def rms(a): return float(np.sqrt(np.mean(np.asarray(a)**2)))

def fd_1d(P,x,times,nx=801,nt=400):
    """Independent classical centered FD-CN, with two half BE startup
    steps; asymptotic boundary data, not exact option prices."""
    from scipy.sparse import diags,eye
    from scipy.sparse.linalg import splu
    grid=np.linspace(-2.,2.,nx);dx=grid[1]-grid[0];dt=1/nt
    left=-.5*P.C[0,0]/dx**2+P.b[0]/(2*dx)
    right=-.5*P.C[0,0]/dx**2-P.b[0]/(2*dx)
    mid=P.C[0,0]/dx**2+P.r
    L=diags([left,mid,right],[-1,0,1],shape=(nx-2,nx-2),format='csc')
    I=eye(nx-2,format='csc'); fac=splu(I+dt/2*L);R=I-dt/2*L
    def bc(t):
        return np.array([0.,max(np.exp(grid[-1]-P.div[0]*t)-P.strike*np.exp(-P.r*t),0.)])
    def g(t):
        b=bc(t); f=np.zeros(nx-2);f[0]=-left*b[0];f[-1]=-right*b[1];return f
    u=P.payoff(grid[1:-1,None])
    hist=[P.payoff(grid[:,None])]
    for j in range(nt):
        t=j*dt
        if j==0:
            u=fac.solve(u+dt/2*g(dt/2));u=fac.solve(u+dt/2*g(dt))
        else: u=fac.solve(R@u+dt/2*(g(t)+g(t+dt)))
        b=bc(t+dt);hist.append(np.r_[b[0],u,b[1]])
    return np.column_stack([np.interp(x[:,0],grid,hist[int(round(t*nt))]) for t in times])

def run_case(P,seed,a):
    m=1+a.degree*P.d+P.d*(P.d-1)//2
    if m>a.max_working or m>=a.points:
        raise ValueError(f'working bank {m} exceeds cap {a.max_working} or spatial sample count {a.points}')
    estimated_gib=8*12*(a.points+a.validation)*m/2**30
    if estimated_gib>a.max_matrix_gb:
        raise ValueError(f'conservative dense workspace estimate {estimated_gib:.2f} GiB exceeds cap')
    st=time.perf_counter()
    x=states(P.d,a.points,seed)
    xv=states(P.d,a.validation,seed+100000)
    initial=P.payoff(x)
    V,L=bank(P,x,a.degree);Vv,Lv=bank(P,xv,a.degree)
    base_seconds=time.perf_counter()-st
    w=np.ones(len(V));wv=np.ones(len(Vv))
    # As in Paper 1: graph-condition the working bank, normalize prescribed
    # input, project anchor, repeated full-operator shifted solves.
    st=time.perf_counter()
    C=svd_basis(V,L,w,V.shape[1],.03,1e-11)
    V0,L0,Vv0,Lv0=(z@C for z in (V,L,Vv,Lv))
    h=initial[:,None]/max(rms(initial),1e-300)
    hv=P.payoff(xv)[:,None]/max(rms(initial),1e-300)
    B0=la.lstsq(V0,h,cond=1e-12)[0]
    B,dtr,dva=shifted(V0,L0,w,h,(1.,4.,16.,64.,256.,1024.),4,'power',hv,Vv0,Lv0,wv)
    B=np.column_stack([B0,B])
    candidates=[z@B for z in (V0,L0,Vv0,Lv0)]
    aux_seconds=time.perf_counter()-st
    # The solver receives only initial data and operator values. References
    # are computed after every fitted prediction has been frozen.
    preds=[]
    st=time.perf_counter()
    yh,res,Vval,meta=recover(P,*candidates,initial,TIMES,a.rank,a.time_degree,a.slabs)
    rank=meta['rank']
    preds.append(('initial-resolvent',yh,res,Vval,meta,base_seconds+aux_seconds+time.perf_counter()-st,dtr,dva,aux_seconds,B.shape[1]))
    for method,cap in [('fixed-matched',rank),('fixed-full',V.shape[1])]:
        if cap*a.time_degree>a.max_local:
            print(f'  skipping {method}: {cap*a.time_degree} > local cap {a.max_local}',flush=True)
            continue
        st=time.perf_counter()
        yh,res,Vval,meta=recover(P,V,L,Vv,Lv,initial,TIMES,cap,a.time_degree,a.slabs)
        preds.append((method,yh,res,Vval,meta,base_seconds+time.perf_counter()-st,np.nan,np.nan,0.,V.shape[1]))
    if P.case=='F1':
        st=time.perf_counter()
        yh=fd_1d(P,xv,TIMES)
        preds.append(('FD-CN-1D',yh,None,None,dict(rank=799,local_rank=799,space_time_unknowns=799*400),time.perf_counter()-st,np.nan,np.nan,0.,799))
    st=time.perf_counter()
    Y,U,ref_kind=reference_grid(P,xv,TIMES,2**a.reference_power,a.scrambles,a.reference_seed)
    reference_seconds=time.perf_counter()-st
    denom=rms(Y[:,1:])
    kink=np.abs(P.intrinsic(xv))<=.05
    rows=[]
    for method,yh,res,Vval,meta,sec,dt,dv,aux,raw in preds:
        proj=np.nan
        if Vval is not None and len(Vval)>=2*Vval.shape[1]:
            z=la.lstsq(Vval,Y[:,1:],cond=1e-11)[0]
            proj=rms(Vval@z-Y[:,1:])/denom
        row=dict(case=P.case,dimension=P.d,correlation=P.correlation,seed=seed,method=method,
                 **meta,raw_candidates=raw,working_bank=V.shape[1],points=len(x),validation=len(xv),
                 p=a.degree,time_degree=a.time_degree,slabs=a.slabs,reference_paths=2**a.reference_power,
                 reference_scrambles=a.scrambles,relative_rms=rms(yh[:,1:]-Y[:,1:])/denom,
                 initial_relative_rms=rms(yh[:,0]-Y[:,0])/max(rms(Y[:,0]),1e-300),
                 at_tau_001_relative_rms=rms(yh[:,1]-Y[:,1])/max(rms(Y[:,1]),1e-300),
                 near_kink_absolute_rms=rms((yh[:,1:]-Y[:,1:])[kink]) if kink.any() else np.nan,
                 near_kink_fraction=float(kink.mean()),reference_rms=denom,
                 reference_uncertainty_over_rms=rms(U[:,1:])/denom,
                 reference_type=ref_kind,negative_fraction=float((yh[:,1:]< -1e-10).mean()),
                 sample_projection_oracle=proj,
                 sampled_residual_over_price=rms(res[:,1:])/denom if res is not None else np.nan,
                 heldout_shift_defect=dv,training_shift_defect=dt,
                 setup_aux_seconds=aux,total_solver_seconds=sec,reference_seconds=reference_seconds,
                 status='ok' if np.isfinite(yh).all() else 'nonfinite')
        rows.append(row)
        print(f"  {method:18} rank={row['rank']:4} RMS={row['relative_rms']:.6g}  initial={row['initial_relative_rms']:.6g}",flush=True)
    np.savez_compressed(a.output/f'{P.case}_d{P.d}_{P.correlation}_{seed}.npz',x=xv,t=TIMES,Y=Y,U=U,
                        **{m:yp for m,yp,*_ in preds})
    return rows

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--cases',nargs='+',choices=CASES,default=list(CASES))
    p.add_argument('--dims',nargs='+',type=int,default=[1,2,8])
    p.add_argument('--correlations',nargs='+',choices=CORRELATIONS,default=['equicorrelation'])
    p.add_argument('--seeds',nargs='+',type=int,default=[42])
    p.add_argument('--points',type=int,default=1024)
    p.add_argument('--validation',type=int,default=256)
    p.add_argument('--degree',type=int,default=6)
    p.add_argument('--time-degree',type=int,default=6)
    p.add_argument('--slabs',type=int,default=16)
    p.add_argument('--rank',type=int,default=32)
    p.add_argument('--max-local',type=int,default=600)
    p.add_argument('--max-working',type=int,default=1200)
    p.add_argument('--max-matrix-gb',type=float,default=4.)
    p.add_argument('--reference-power',type=int,default=12)
    p.add_argument('--scrambles',type=int,default=8)
    p.add_argument('--reference-seed',type=int,default=90001)
    p.add_argument('--output',type=Path,default=Path('results/pilot'))
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    with open(a.output/'settings.json','w') as f:
        json.dump(dict(**{k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,machine=platform.machine()),f,indent=2)
    rows=[]
    for case in a.cases:
        for d in a.dims:
            if (case=='F1' and d!=1) or (case!='F1' and d<2) or (case=='F5' and d%2): continue
            for corr in (a.correlations if d>1 else a.correlations[:1]):
                for seed in a.seeds:
                    print(f'{case}, {d}D, {corr}, seed {seed}',flush=True)
                    try:
                        rows.extend(run_case(Model(case,d,corr),seed,a))
                    except (MemoryError,ValueError,la.LinAlgError) as e:
                        rows.append(dict(case=case,dimension=d,correlation=corr,seed=seed,method='case_failure',status=type(e).__name__+': '+str(e)))
                        print('  FAILED:',e,flush=True)
                    keys=list(dict.fromkeys(k for row in rows for k in row))
                    with open(a.output/'records.csv','w',newline='') as f:
                        wr=csv.DictWriter(f,fieldnames=keys);wr.writeheader();wr.writerows(rows)
    print('Records:',a.output/'records.csv')
if __name__=='__main__':main()
