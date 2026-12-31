"""Reference-free homogeneous slab propagation diagnostics.
This is the actual free-continuation map of the least-squares solver,
not an eigenvalue approximation of the target Black–Scholes generator.
Finite sampled spatial graph metric only."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse
from pathlib import Path
import numpy as np
from scipy import linalg as la
from models import Model
from verify_results11 import raw
from recover13 import Recovery13
from graph13 import graph
from run_stage6 import write_csv

def slab_map(solver,dt):
    """Exact affine slope in the incoming coefficient vector.
    Source changes the intercept, not this map."""
    X,U,_=solver.cache[round(dt,15)]
    rhs=-np.kron(np.sqrt(solver.wt)[:,None],solver.B)
    coeff=X@(U.T@rhs)
    E=np.kron(solver.end[None,:],np.eye(solver.r))
    return np.eye(solver.r)+E@coeff

def propagation(V,L,mesh,groups):
    sol=Recovery13(V,L,mesh,groups);r=V.shape[1]
    _,s,vt=la.svd(graph(V,L),full_matrices=False)
    if s[-1]<=s[0]*1e-12:raise ValueError('spatial graph rank loss')
    M=s[:,None]*vt;Mi=vt.T/s[None,:]
    # Value least-squares projected generator is auxiliary diagnostic;
    # actual continuous slab map below is primary.
    lam=la.eigvals(la.lstsq(V,L,cond=1e-11)[0])
    pref=np.eye(r);prefix_log=0.;logs=[];cache={}
    for j,dt in enumerate(np.diff(mesh)):
        k=round(dt,15)
        if k not in cache:
            H=M@slab_map(sol,dt)@Mi
            cache[k]=(H,float(la.svdvals(H)[0]),float(max(abs(la.eigvals(H)))))
        H,norm,rho=cache[k];pref=H@pref
        scale=float(la.svdvals(pref)[0])
        if scale>0:pref/=scale;prefix_log+=np.log10(scale)
        logs.append(dict(slab=j,dt=dt,step_norm=norm,step_spectral_radius=rho,prefix_log10_norm=prefix_log))
    info=dict(min_projected_generator_real=float(lam.real.min()),max_step_norm=max(q['step_norm'] for q in logs),max_step_spectral_radius=max(q['step_spectral_radius'] for q in logs),
              max_prefix_log10_norm=max(q['prefix_log10_norm'] for q in logs),final_prefix_log10_norm=logs[-1]['prefix_log10_norm'])
    return info,logs

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('stage13_results/main'));p.add_argument('--post',type=Path,default=Path('stage13_results/post_screen'));p.add_argument('--output',type=Path,default=Path('stage13_results/propagation'));a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    rows=[];logs=[]
    for path in sorted(a.root.glob('*_fit.npz')):
        if not path.with_name(path.name.replace('_fit.npz','_records.csv')).exists():continue
        stem=path.name.removesuffix('_fit.npz');case,d,seed=stem.split('_');P=Model(case,int(d[1:]));seed=int(seed)
        f=np.load(path);ix=f['assets'].tolist();mesh=f['mesh']
        arrays={k:raw(P,f[k+'_x'],ix) for k in ('uniform','fixed','adaptive')};arrays['screened']=arrays['adaptive']
        for k,(V,L) in arrays.items():
            C=f[k+'_C'];info,sl=propagation(V@C,L@C,mesh,f[k+'_groups'])
            rows.append(dict(case=case,d=P.d,seed=seed,design=k,**info))
            logs.extend(dict(case=case,d=P.d,seed=seed,design=k,**r) for r in sl)
        for name,ppath in [('post_screen',a.post/path.name),('transport_design',Path('stage13_results/transport_design')/path.name)]:
            if ppath.exists():
                with np.load(ppath) as q:
                    V,L=arrays['adaptive'] if name=='post_screen' else raw(P,q['x'],ix)
                    C=q['C'];info,sl=propagation(V@C,L@C,mesh,q['groups'])
                    rows.append(dict(case=case,d=P.d,seed=seed,design=name,**info));logs.extend(dict(case=case,d=P.d,seed=seed,design=name,**r) for r in sl)
        print(stem,[(r['design'],round(r['max_prefix_log10_norm'],3),round(r['min_projected_generator_real'],3)) for r in rows if r['case']==case and r['d']==P.d and r['seed']==seed],flush=True)
        write_csv(a.output/'records.csv',rows);write_csv(a.output/'slabs.csv',logs)
if __name__=='__main__':main()
