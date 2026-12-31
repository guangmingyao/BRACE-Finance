"""Stage 7: grouped factor cumulants, compact switching, independent
residual-selected action compression and Greek validation.
Only model data/known payoff and operator are used until all predictions freeze.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,csv,json,platform,time
from pathlib import Path
import numpy as np
import scipy
from scipy.special import roots_legendre
from scipy import linalg as la
from models import Model,states,CASES,CORRELATIONS,TIMES
from grouped7 import grouped_bank
from switch7 import compact_max_bank,dual_max_bank
from operator_basis import operator_bank
from enrich6 import repeated,compress,SHIFTS
from action7 import GRID7
from paper1_core import svd_basis
from recovery5 import solve
from references import reference_grid,rqmc,maximum_quadrature,geometric_call
from reference_refinement import conditional_rqmc
from greeks7 import reference_greeks
from run_stage6 import evaluate,TALL,write_csv,rms
from run_pilot import fd_1d

G_TIMES=np.array([.001,.01,.05,.25,.5,1.])
def timed(f,*a,**kw):
    t=time.perf_counter();out=f(*a,**kw);return out,time.perf_counter()-t

def bank(P,x,args):
    if P.case in ('F3','F5'):return grouped_bank(P,x)
    if P.case=='F4':return (dual_max_bank if getattr(args,'switch_pool','compact')=='dual' else compact_max_bank)(P,x,args.switch_order,args.switch_factors)
    return operator_bank(P,x,'union')

def reference(P,x,seed,args):
    old=Path('stage6_results/main')/f'{P.case}_d{P.d}_{seed}.npz'
    if P.correlation=='equicorrelation' and old.exists():
        with np.load(old) as f:
            if np.array_equal(x,f['x']) and np.array_equal(TALL,f['t']):
                return f['Y'],f['U'],'archived Stage 6 independent reference'
    if P.case in ('F3','F5'):
        vals=[conditional_rqmc(P,x,t,2**args.refpower,args.refreps,seed=751001) for t in TALL]
        Y,U=(np.column_stack(y) for y in zip(*vals))
        return Y,U,f'conditional RQMC {2**args.refpower}x{args.refreps}'
    Y,U,kind=reference_grid(P,x,TALL,2**args.refpower,args.refreps,751001)
    return Y,U,kind

def score_grid(slabs=64):
    z,w=roots_legendre(7);t=((np.arange(slabs)[:,None]+(z[None,:]+1)/2)/slabs).ravel()
    wt=np.tile(w/(2*slabs),slabs)
    return t,wt
def score(V,L,Z,DZ,h,tidx,wt):
    initial=rms(V@Z[:,0]-h)
    R=V@DZ[:,tidx]+L@Z[:,tidx]
    residual=np.sqrt(np.mean((R*R)@wt))
    return (initial+residual)/max(rms(h),1e-300),initial,residual

def compare(P,seed,args):
    print('CASE',P.case,P.d,P.correlation,seed,flush=True)
    (x,xv,xs),sample_sec=timed(lambda:(states(P.d,args.points,seed),states(P.d,args.validation,seed+100000),
                                      states(P.d,args.selection,seed+200000)))
    h,hsel=P.payoff(x),P.payoff(xs);w=np.ones(len(x))
    (V,L,_),train_sec=timed(bank,P,x,args)
    (Vs,Ls,_),select_sec=timed(bank,P,xs,args)
    (Vv,Lv,_),eval_sec=timed(bank,P,xv,args)
    qt,qw=score_grid();tt=np.unique(np.r_[TALL,qt]);jq=np.searchsorted(tt,qt);jout=np.searchsorted(tt,TALL)
    methods=[];candidate_records=[]
    base=dict(case=P.case,d=P.d,correlation=P.correlation,seed=seed,points=len(x),validation=len(xv),selection=len(xs),
              raw_bank=V.shape[1],bank_train_seconds=train_sec,bank_selection_seconds=select_sec,bank_eval_seconds=eval_sec,
              raw_train_bytes=V.nbytes+L.nbytes,raw_eval_bytes=Vv.nbytes+Lv.nbytes)
    def pde(label,C,transform_sec,action_sec,select_candidate=False):
        st=time.perf_counter();A,D=V@C,L@C
        Z,DZ,meta=solve(A,D,w,h,tt,6,64)
        rt=time.perf_counter()-st
        st=time.perf_counter();phi=Vv@C;pred=phi@Z[:,jout];res=phi@DZ[:,jout]+(Lv@C)@Z[:,jout]
        ev=time.perf_counter()-st
        st=time.perf_counter();eta,initial,rr=score(Vs@C,Ls@C,Z,DZ,hsel,jq,qw);sc=time.perf_counter()-st
        offline=sample_sec+train_sec+select_sec+action_sec+transform_sec+rt+sc
        row=dict(base,method=label,rank=C.shape[1],factorizations=meta['factorizations'],space_time_unknowns=meta['unknowns'],
                 action_seconds=action_sec,compression_seconds=transform_sec,recovery_seconds=rt,score_seconds=sc,
                 selection_score=eta,selection_initial=initial,selection_residual=rr,
                 offline_seconds=offline,online_seconds=eval_sec+ev,total_seconds=offline+eval_sec+ev)
        entry=(row,pred,phi,res,C,Z[:,jout])
        methods.append(entry)
        if select_candidate:candidate_records.append(entry)
        print(label,'rank',C.shape[1],'score',round(eta,8),'sec',round(row['total_seconds'],3),flush=True)
        return entry
    diag=[]
    if P.case in ('F1','F2'):
        C,ct=timed(compress,V,L,w,32);pde('analytic_case_BRACE',C,ct,0)
    else:
        (B,D6),a6=timed(repeated,V,L,w,h,Vs,Ls,hsel,SHIFTS,3)
        (W,D7),a7=timed(repeated,V,L,w,h,Vs,Ls,hsel,GRID7,4)
        diag=[dict(case=P.case,d=P.d,correlation=P.correlation,seed=seed,grid=tag,**r) for tag,d in [('stage6',D6),('dense',D7)] for r in d]
        C,ct=timed(compress,V,L,w,18,B);pde('actions18',C,ct,a6,True)
        for cap in (18,24):
            C,ct=timed(compress,V,L,w,cap,W);pde(f'dense_equilibrated{cap}',C,ct,a7,cap==18)
            def pod():return W@svd_basis(V@W,L@W,w,cap,.03,1e-10,normalize=False)
            C,ct=timed(pod);pde(f'dense_POD{cap}',C,ct,a7,cap==18)
        # Selection does NOT see validation values or price references. Charge
        # all three candidate solves, plus both action grids, once each.
        best=min(candidate_records,key=lambda q:q[0]['selection_score'])
        row,pred,phi,res,C,Z=best
        extra=a6+a7+sum(q[0]['compression_seconds']+q[0]['recovery_seconds']+q[0]['score_seconds'] for q in candidate_records)
        off=sample_sec+train_sec+select_sec+extra
        row=dict(row,method='residual_selected18',selected_from=row['method'],offline_seconds=off,total_seconds=off+row['online_seconds'])
        methods.append((row,pred,phi,res,C,Z))
        C,ct=timed(compress,V,L,w,96);pde('expanded_full',C,ct,0)
        # Generic raw compression at the action rank, controlling for rank.
        C,ct=timed(compress,V,L,w,18);pde('raw_matched18',C,ct,0)
    # Greeks: same independent query states, same finite-difference step for
    # each recovered price, no reference values yet. Only selected method
    # and stage6 action baseline; high-order differences are a diagnostic.
    greek_data={};gx=None
    if args.greek_points:
        gx=states(P.d,args.greek_points,seed+300000)
        assets=[0,P.d-1] if P.case=='F5' else [0]
        chosen=[q for q in methods if q[0]['method'] in ('analytic_case_BRACE','actions18','residual_selected18','expanded_full')]
        gix=np.searchsorted(TALL,G_TIMES);hv=.0002
        if chosen:
            B0=bank(P,gx,args)[0]
            for asset in assets:
                e=np.zeros(P.d);e[asset]=hv
                Bp=bank(P,gx+e,args)[0];Bm=bank(P,gx-e,args)[0]
                for row,_,_,_,C,Z in chosen:
                    co=C@Z[:,gix];m=B0@co;plus=Bp@co;minus=Bm@co
                    dx=(plus-minus)/(2*hv);dxx=(plus+minus-2*m)/(hv*hv);S=np.exp(gx[:,asset,None])
                    greek_data[(row['method'],asset)]=np.stack([dx/S,(dxx-dx)/S**2],axis=-1)
    def direct(label,make,**extra):
        pred,sec=timed(make)
        methods.append((dict(case=P.case,d=P.d,correlation=P.correlation,seed=seed,method=label,
               validation=len(xv),offline_seconds=0.,online_seconds=sec,total_seconds=sec,**extra),pred,None,None,None,None))
        print(label,round(sec,3),flush=True)
    if P.case in ('F1','F2'):
        direct('analytic',lambda:np.column_stack([geometric_call(P,xv,t) for t in TALL]))
        if P.case=='F1':direct('FD_CN_1D',lambda:fd_1d(P,xv,TALL,801,10000))
    elif not args.no_direct:
        for power in args.direct_powers:
            direct(f'RQMC_{2**power}x2',lambda power=power:np.column_stack([rqmc(P,xv,t,2**power,2,seed+800000)[0] for t in TALL]))
            if P.case in ('F3','F5'):
                direct(f'conditional_RQMC_{2**power}x2',lambda power=power:np.column_stack([conditional_rqmc(P,xv,t,2**power,2,seed+900000)[0] for t in TALL]))
        if P.case=='F4' and P.correlation in ('equicorrelation','independent'):
            for nz,ny in ((8,32),(16,64)):
                direct(f'conditional_GH_GL_{nz}x{ny}',lambda nz=nz,ny=ny:np.column_stack([maximum_quadrature(P,xv,t,nz,ny) for t in TALL]))
    # Freeze all predictions before reading/calculating truth.
    (Y,U,kind),refsec=timed(reference,P,xv,seed,args)
    rows=[];preds={}
    for row,pred,phi,res,_,_ in methods:
        row.update(evaluate(Y,U,pred,phi,res),reference_kind=kind,reference_seconds=refsec,status='ok' if np.isfinite(pred).all() else 'nonfinite')
        rows.append(row);preds[row['method']]=pred
        print(row['method'],'RMS',row['relative_rms'],'proj',row.get('projection_rms'),flush=True)
    path=args.output/f'{P.case}_d{P.d}_{P.correlation}_{seed}.npz'
    np.savez_compressed(path,x=xv,t=TALL,Y=Y,U=U,**preds)
    grows=[]
    if greek_data:
        refs={};unc={}
        for asset in assets:
            a,b=zip(*(reference_greeks(P,gx,t,asset,args.greek_power,args.greek_reps) for t in G_TIMES))
            refs[asset]=np.stack(a,axis=1);unc[asset]=np.stack(b,axis=1)
        gpred={}
        for (method,asset),p in greek_data.items():
            y,u=refs[asset],unc[asset]
            for j,t in enumerate(G_TIMES):
                den=np.sqrt(np.mean(y[:,j]**2,axis=0));err=np.sqrt(np.mean((p[:,j]-y[:,j])**2,axis=0))/np.maximum(den,1e-300)
                un=np.sqrt(np.mean(u[:,j]**2,axis=0))/np.maximum(den,1e-300)
                grows.append(dict(case=P.case,d=P.d,correlation=P.correlation,seed=seed,method=method,asset=asset,tau=t,
                                  delta_relative_rms=err[0],gamma_relative_rms=err[1],delta_reference_uncertainty=un[0],gamma_reference_uncertainty=un[1],
                                  delta_absolute_rms=err[0]*den[0],gamma_absolute_rms=err[1]*den[1]))
            gpred[f'{method}_a{asset}']=p
        np.savez_compressed(args.output/f'greeks_{path.name}',x=gx,t=G_TIMES,**{f'Y_a{k}':v for k,v in refs.items()},**{f'U_a{k}':v for k,v in unc.items()},**gpred)
    return rows,diag,grows

def main():
    p=argparse.ArgumentParser();p.add_argument('--cases',nargs='+',choices=CASES,default=['F4','F5'])
    p.add_argument('--dims',nargs='+',type=int,default=[8]);p.add_argument('--seeds',nargs='+',type=int,default=[42,142,242])
    p.add_argument('--correlation',choices=CORRELATIONS,default='equicorrelation')
    p.add_argument('--points',type=int,default=4096);p.add_argument('--validation',type=int,default=256);p.add_argument('--selection',type=int,default=128)
    p.add_argument('--switch-pool',choices=['compact','dual'],default='compact');p.add_argument('--switch-order',type=int,default=32);p.add_argument('--switch-factors',type=int,default=8)
    p.add_argument('--refpower',type=int,default=14);p.add_argument('--refreps',type=int,default=8)
    p.add_argument('--greek-points',type=int,default=64);p.add_argument('--greek-power',type=int,default=14);p.add_argument('--greek-reps',type=int,default=8)
    p.add_argument('--direct-powers',nargs='+',type=int,default=[10,12]);p.add_argument('--no-direct',action='store_true')
    p.add_argument('--output',type=Path,default=Path('stage7_results/main'))
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'settings.json').write_text(json.dumps(dict(vars(args),python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,threads=1,shifts_stage6=SHIFTS,shifts_dense=GRID7),default=str,indent=2))
    allr=[];alld=[];allg=[]
    for c in args.cases:
        for d in ([1] if c=='F1' else args.dims):
            for seed in args.seeds:
                rows,diag,greeks=compare(Model(c,d,args.correlation),seed,args)
                allr.extend(rows);alld.extend(diag);allg.extend(greeks)
                write_csv(args.output/'records.csv',allr);write_csv(args.output/'shift_defects.csv',alld);write_csv(args.output/'greeks.csv',allg)
if __name__=='__main__':main()
