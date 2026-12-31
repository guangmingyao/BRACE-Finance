"""Controlled Stage 4 probe. No reference prices are loaded until after
all reconstruction predictions for a case have been frozen.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,csv,json,time,platform
from pathlib import Path
import numpy as np
import scipy
from scipy import linalg as la
from models import Model,states,TIMES,CASES,CORRELATIONS
from baseline import recover
from operator_basis import operator_bank,EPS,SCALES
from switch_basis import switching_union,switching_total,switching_factor
from moment_basis import moment_union
from paper1_core import shifted,svd_basis,strong
from run_pilot import rms
from references import reference_grid

def fits(P,V,L,Vv,Lv,initial,initialv,args):
    """Same time solver as stage 1. The shifted variant is a compression
    ablation in the same working space, with no new external data."""
    w=np.ones(len(V));wv=np.ones(len(Vv))
    for cap in args.ranks:
        st=time.perf_counter()
        yp,res,phi,meta=recover(P,V,L,Vv,Lv,initial,TIMES,cap,args.time_degree,args.slabs)
        yield dict(method='direct',cap=cap,yp=yp,res=res,phi=phi,meta=meta,
                   recovery_seconds=time.perf_counter()-st,aux_seconds=0.,shift_defect=np.nan)
    if args.shifted:
        st=time.perf_counter()
        C=svd_basis(V,L,w,V.shape[1],.03,1e-11)
        V0,L0,Vv0,Lv0=(z@C for z in (V,L,Vv,Lv))
        scale=max(rms(initial),1e-300)
        h=initial[:,None]/scale;hv=initialv[:,None]/scale
        B0=la.lstsq(V0,h,cond=1e-12)[0]
        B,_,defect=shifted(V0,L0,w,h,(1.,4.,16.,64.,256.,1024.),4,'power',hv,Vv0,Lv0,wv)
        B=np.column_stack((B0,B))
        W=[z@B for z in (V0,L0,Vv0,Lv0)]
        auxsecs=time.perf_counter()-st
        st=time.perf_counter()
        yp,res,phi,meta=recover(P,*W,initial,TIMES,max(args.ranks),args.time_degree,args.slabs)
        yield dict(method='shifted',cap=max(args.ranks),yp=yp,res=res,phi=phi,meta=meta,
                   recovery_seconds=time.perf_counter()-st,aux_seconds=auxsecs,shift_defect=defect)

def run(P,seed,args):
    if P.case=='F4' and P.d>32:raise ValueError('F4 pilot derivative workspace cap d<=32')
    if any(k.startswith('moment') for k in args.banks) and P.case not in ('F3','F5'):raise ValueError('moment banks apply to F3/F5 only')
    if any(k.startswith('switch') for k in args.banks) and P.case!='F4':raise ValueError('switch banks apply to F4 only')
    x=states(P.d,args.points,seed);xv=states(P.d,args.validation,seed+100000)
    initial=P.payoff(x);initialv=P.payoff(xv);preds=[]
    for kind in args.banks:
        st=time.perf_counter()
        if kind=='switch-factor':
            V,L,labels=switching_factor(P,x);Vv,Lv,_=switching_factor(P,xv)
        elif kind.startswith('switch'):
            base='union' if kind.endswith('union') else 'payoff'
            make=switching_total if kind.startswith('switch-total') else switching_union
            V,L,labels=make(P,x,base);Vv,Lv,_=make(P,xv,base)
        elif kind.startswith('moment'):
            base='union' if kind=='moment-union' else 'payoff'
            V,L,labels=moment_union(P,x,base);Vv,Lv,_=moment_union(P,xv,base)
        else:
            V,L,labels=operator_bank(P,x,kind);Vv,Lv,_=operator_bank(P,xv,kind)
        setup=time.perf_counter()-st
        for row in fits(P,V,L,Vv,Lv,initial,initialv,args):
            row.update(bank=kind,raw=len(labels),setup_seconds=setup)
            preds.append(row)
    # References are isolated from approximation, compression and recovery.
    refpath=args.reference_archive/f'{P.case}_d{P.d}_{P.correlation}_{seed}.npz'
    ref_t=time.perf_counter()
    use_conditional=args.conditional_reference and P.case in ('F3','F5')
    if refpath.exists() and not use_conditional:
        with np.load(refpath) as f:
            if np.array_equal(xv,f['x']) and np.array_equal(TIMES,f['t']):
                Y=f['Y'];U=f['U'];ref_label='frozen stage1 archive'
            else:Y=U=None
    else:Y=U=None
    if Y is None:
        if use_conditional:
            from reference_refinement import conditional_rqmc
            pairs=[conditional_rqmc(P,xv,t,2**args.reference_power,args.scrambles) for t in TIMES]
            Y=np.column_stack([q[0] for q in pairs]);U=np.column_stack([q[1] for q in pairs]);ref_label='conditional RQMC'
        else:
            Y,U,ref_label=reference_grid(P,xv,TIMES,2**args.reference_power,args.scrambles,90001)
    ref_secs=time.perf_counter()-ref_t
    denom=rms(Y[:,1:]);rows=[];saved={}
    kink=np.abs(P.intrinsic(xv))<=.05
    for f in preds:
        yp,res,phi,meta=f['yp'],f['res'],f['phi'],f['meta']
        cap=f['cap'];rank=meta['rank'];ident=f"{f['bank']}_{f['method']}_{cap}"
        # Best empirical projection; not used in any method.
        oracle=la.lstsq(phi,Y[:,1:],cond=1e-11)[0]
        projected=phi@oracle
        row=dict(case=P.case,d=P.d,correlation=P.correlation,seed=seed,bank=f['bank'],method=f['method'],rank_cap=cap,rank=rank,
                 raw_candidates=f['raw'],points=args.points,validation=args.validation,time_degree=args.time_degree,slabs=args.slabs,
                 relative_rms=rms(yp[:,1:]-Y[:,1:])/denom,
                 projection_rms=rms(projected-Y[:,1:])/denom,
                 recovery_gap_rms=rms(yp[:,1:]-projected)/denom,
                 initial_rms=rms(yp[:,0]-Y[:,0])/max(rms(Y[:,0]),1e-300),
                 tau001_relative_rms=rms(yp[:,1]-Y[:,1])/max(rms(Y[:,1]),1e-300),
                 tau1_relative_rms=rms(yp[:,-1]-Y[:,-1])/max(rms(Y[:,-1]),1e-300),
                 residual_over_price=rms(res[:,1:])/denom,
                 near_kink_rms=rms((yp[:,1:]-Y[:,1:])[kink])/denom if kink.any() else np.nan,
                 kink_fraction=np.mean(kink),
                 negative_fraction=np.mean(yp[:,1:]<-1e-10),min_price=np.min(yp[:,1:]),
                 reference_uncertainty=rms(U[:,1:])/denom,reference_kind=ref_label,
                 setup_seconds=f['setup_seconds'],aux_seconds=f['aux_seconds'],recovery_seconds=f['recovery_seconds'],
                 total_seconds=f['setup_seconds']+f['aux_seconds']+f['recovery_seconds'],
                 reference_seconds=ref_secs,shift_defect=f['shift_defect'],
                 status=('nonfinite' if not np.isfinite(yp).all() else ('numerical_failure' if rms(yp[:,1:]-Y[:,1:])/denom>1 else 'ok')))
        rows.append(row);saved[ident]=yp
        print(f"{P.case} {P.d:2d}D {seed} {ident:25s} r={rank:3d} err={row['relative_rms']:.5g} proj={row['projection_rms']:.5g} init={row['initial_rms']:.5g} res={row['residual_over_price']:.5g}",flush=True)
    np.savez_compressed(args.output/f'{P.case}_d{P.d}_{P.correlation}_{seed}.npz',x=xv,t=TIMES,Y=Y,U=U,**saved)
    return rows

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--cases',nargs='+',choices=CASES,default=list(CASES))
    p.add_argument('--dims',nargs='+',type=int,default=[1,8])
    p.add_argument('--correlations',nargs='+',choices=CORRELATIONS,default=['equicorrelation'])
    p.add_argument('--seeds',nargs='+',type=int,default=[42])
    p.add_argument('--banks',nargs='+',choices=('payoff','weighted','adaptive','union','switch','switch-union','switch-total','switch-total-union','switch-factor','moment','moment-union'),default=['payoff','weighted','adaptive','union'])
    p.add_argument('--ranks',nargs='+',type=int,default=[32])
    p.add_argument('--points',type=int,default=4096)
    p.add_argument('--validation',type=int,default=256)
    p.add_argument('--time-degree',type=int,default=6)
    p.add_argument('--slabs',type=int,default=16)
    p.add_argument('--shifted',action='store_true')
    p.add_argument('--conditional-reference',action='store_true')
    p.add_argument('--reference-power',type=int,default=12)
    p.add_argument('--scrambles',type=int,default=8)
    p.add_argument('--reference-archive',type=Path,default=Path('reference_archive'))
    p.add_argument('--output',type=Path,default=Path('results/pilot'))
    a=p.parse_args()
    if max(a.ranks)*a.time_degree>768:raise ValueError('local coefficient cap exceeded (768)')
    if min(a.ranks)<1 or max(a.ranks)>a.validation//2:raise ValueError('require rank cap <= validation/2')
    a.output.mkdir(parents=True,exist_ok=True)
    (a.output/'settings.json').write_text(json.dumps(dict(**{k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},numpy=np.__version__,scipy=scipy.__version__,python=platform.python_version(),eps=EPS,scales=SCALES),indent=2))
    rows=[]
    for case in a.cases:
        for d in a.dims:
            if (case=='F1' and d!=1) or (case!='F1' and d<2) or (case=='F5' and d%2):continue
            for corr in (a.correlations if d>1 else a.correlations[:1]):
                for seed in a.seeds:
                    rows+=run(Model(case,d,corr),seed,a)
                    with (a.output/'records.csv').open('w',newline='') as f:
                        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
