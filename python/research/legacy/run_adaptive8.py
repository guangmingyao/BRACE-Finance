"""Defensive residual-driven proposal experiments (F5).
Compare equal total sample budgets, same frozen query points, reference,
rank and time recovery. Pilot and final solves do not see reference prices.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,json,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from models import Model,states,TIMES
from grouped7 import grouped_bank
from enrich6 import compress,repeated,SHIFTS
from recovery8 import solve_forced,mesh8,quadrature_grid
from adaptive8 import draw,adapt,FIXED,mixture_weight
from sampling5 import sample
from run_stage6 import evaluate,TALL,write_csv,rms
from run_stage7 import timed
from collective7 import conditional_collective
from run_lift8 import load_price_ref

def study(P,seed,args):
    n=args.points;p=args.pilot;d=P.d
    xv=states(d,args.validation,seed+100000);xs=states(d,128,seed+200000)
    (Vs,Ls,_),ss=timed(grouped_bank,P,xs);hs=P.payoff(xs)
    (Vv,Lv,_),es=timed(grouped_bank,P,xv)
    qt,qw=quadrature_grid(mesh8(),7);tt=np.unique(np.r_[TALL,qt]);jq=np.searchsorted(tt,qt);jo=np.searchsorted(tt,TALL)
    rows=[];entries=[];alloc=[]
    def build(x,w):
        (V,L,_),bt=timed(grouped_bank,P,x);h=P.payoff(x)
        (B,_),at=timed(repeated,V,L,w,h,Vs,Ls,hs,SHIFTS,3)
        C,ct=timed(compress,V,L,w,18,B)
        (Z,DZ,meta),rt=timed(solve_forced,V@C,L@C,w,h,tt)
        return C,Z,DZ,dict(bank_seconds=bt,shift_seconds=at,compression_seconds=ct,recovery_seconds=rt,rank=C.shape[1],unknowns=meta['unknowns'])
    # Pilot fit and independent assessment, both charged in total cost.
    st=time.perf_counter()
    xp,wp,_=draw(P,p,seed+1000000)
    Cp,Zp,Dp,pmeta=build(xp,wp)
    xa,wa,_=draw(P,p,seed+2000000)
    Va,La,_=grouped_bank(P,xa);Pa,Da=Va@Cp,La@Cp
    F=(Pa@Zp[:,0]-P.payoff(xa))**2+((Pa@Dp[:,jq]+Da@Zp[:,jq])**2)@qw
    aa,diag=adapt(P,xa,wa,F)
    pilot_sec=time.perf_counter()-st
    # Independent audit of population importance second-moment proxy; not reused in fitting.
    xx,ww,_=draw(P,max(1024,p),seed+5000000)
    Vx,Lx,_=grouped_bank(P,xx);Px,Dx=Vx@Cp,Lx@Cp
    G=(Px@Zp[:,0]-P.payoff(xx))**2+((Px@Dp[:,jq]+Dx@Zp[:,jq])**2)@qw
    sm_fixed=float(np.mean(ww*G**2*mixture_weight(P,xx,FIXED)))
    sm_adapt=float(np.mean(ww*G**2*mixture_weight(P,xx,aa)))
    alloc.append(dict(case=P.case,d=d,seed=seed,**diag,independent_fixed_second_moment=sm_fixed,
                      independent_adaptive_second_moment=sm_adapt,pilot_seconds=pilot_sec))
    print(d,seed,'allocation',aa,'pilot sec',round(pilot_sec,2),'audit ratio',sm_adapt/max(sm_fixed,1e-300),flush=True)
    def go(label,N,proposal,alpha=None,pilot=False):
        st=time.perf_counter()
        if proposal=='mixture':x,w,actual=draw(P,N,seed+3000000,alpha)
        else:x,w=sample(P,N,seed,proposal);actual=None
        sampling_sec=time.perf_counter()-st
        C,Z,DZ,meta=build(x,w)
        st=time.perf_counter();phi=Vv@C;pred=phi@Z[:,jo];res=phi@DZ[:,jo]+(Lv@C)@Z[:,jo]
        online=es+time.perf_counter()-st
        st=time.perf_counter()
        initial=Vs@C@Z[:,0]-hs;rr=Vs@C@DZ[:,jq]+Ls@C@Z[:,jq]
        eta=float(np.sqrt(np.mean(initial**2+(rr**2)@qw)))
        sc=time.perf_counter()-st
        off=ss+sampling_sec+sum(meta[k] for k in ('bank_seconds','shift_seconds','compression_seconds','recovery_seconds'))+sc+(pilot_sec if pilot else 0)
        row=dict(case=P.case,d=d,seed=seed,method=label,points=N,pilot_points=2*p if pilot else 0,
                 total_training_points=N+(2*p if pilot else 0),selection=len(xs),validation=len(xv),**meta,
                 proposal=proposal,allocation='' if actual is None else json.dumps(actual.tolist()),
                 weight_max=float(w.max()),weight_mean=float(w.mean()),ess_fraction=float(w.sum()**2/(w@w*len(w))),
                 positive_payoff_fraction=float(np.mean(P.payoff(x)>0)),independent_residual_score=eta,
                 sampling_seconds=sampling_sec,pilot_seconds=pilot_sec if pilot else 0.,offline_seconds=off,online_seconds=online,total_seconds=off+online)
        entries.append((row,pred,phi,res));print(d,seed,label,round(off+online,3),flush=True)
    go('uniform',n,'uniform')
    go('interface',n,'interface')
    go('transport',n,'transport')
    go('fixed_mixture_half',n-2*p,'mixture',FIXED)
    go('fixed_mixture',n,'mixture',FIXED)
    go('adaptive_equal_budget',n-2*p,'mixture',aa,True)
    go('adaptive_full',n,'mixture',aa,True)
    # Independent direct pricing; time same set of states and times, no reference reuse.
    for power in args.direct_powers:
        (pred,sec)=timed(lambda:np.column_stack([conditional_collective(P,xv,t,2**power,2,seed+800000)[0] for t in TALL]))
        entries.append((dict(case=P.case,d=d,seed=seed,method=f'collective_{2**power}x2',validation=len(xv),
                             offline_seconds=0.,online_seconds=sec,total_seconds=sec,paths=2**power,reps=2),pred,None,None))
    # Freeze all predictions before comparing with the independent reference.
    Y,U,kind=load_price_ref(P,xv,seed,args.refpower)
    audit=Path('stage7_results/audit100')/f'F5_d{d}_equicorrelation_{seed}.npz'
    if audit.exists():
        with np.load(audit) as f:
            if np.array_equal(f['x'],xv):YA,UA,ta=f['Y'],f['U'],f['t']
            else:raise ValueError('incompatible fine audit states')
    else:YA=None
    preds={}
    for row,pred,phi,res in entries:
        row.update(evaluate(Y,U,pred,phi,res),reference_kind=kind,status='ok' if np.isfinite(pred).all() else 'nonfinite')
        if YA is not None:
            j=np.searchsorted(TALL,ta);row.update(fine_audit_rms=rms(pred[:,j]-YA)/rms(YA),fine_reference_uncertainty=rms(UA)/rms(YA))
        rows.append(row);preds[row['method']]=pred
        print(d,seed,row['method'],'RMS',row['relative_rms'],'near',row['near_rms'],flush=True)
    np.savez_compressed(args.output/f'F5_d{d}_{seed}.npz',x=xv,t=TALL,Y=Y,U=U,**preds)
    return rows,alloc

def main():
    p=argparse.ArgumentParser();p.add_argument('--dims',type=int,nargs='+',default=[50,100]);p.add_argument('--seeds',type=int,nargs='+',default=[42,142])
    p.add_argument('--points',type=int,default=2048);p.add_argument('--pilot',type=int,default=512);p.add_argument('--validation',type=int,default=64)
    p.add_argument('--refpower',type=int,default=15);p.add_argument('--direct-powers',type=int,nargs='+',default=[12,14])
    p.add_argument('--output',type=Path,default=Path('stage8_results/adaptive'));a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    if a.points!=4*a.pilot:raise ValueError('equal budget design requires points=4*pilot')
    (a.output/'settings.json').write_text(json.dumps(vars(a),default=str,indent=2));rows=[];diag=[]
    for d in a.dims:
        for seed in a.seeds:
            r,q=study(Model('F5',d),seed,a);rows+=r;diag+=q
            write_csv(a.output/'records.csv',rows);write_csv(a.output/'allocations.csv',diag)
if __name__=='__main__':main()
