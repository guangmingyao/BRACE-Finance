"""Early-maturity lift and forced space-time recovery ablations.
Price/Greek references loaded only after predictions and basis are fixed.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,json,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from models import Model,states,TIMES
from run_stage7 import bank,timed
from run_stage6 import evaluate,TALL,write_csv,rms
from enrich6 import repeated,compress,SHIFTS
from layer8 import short_features,force_actions
from recovery8 import solve_forced,mesh8
from lift8 import LocalLift
from collective7 import conditional_collective
from sampling5 import sample
from greeks7 import reference_greeks,geometric_greeks
from references import reference_grid,geometric_call

GT=np.array([.0001,.0005,.001,.005,.01,.05,.25,.5,1.])
# Keep original TALL for directly matched primary price/near-maturity RMS.
def load_price_ref(P,x,seed,power):
    # Refined Stage 7 match; reference arrays are used only after prediction.
    folders=['stage7_results/refined_f5_8','stage7_results/f4_8','stage7_results/refined_scale','stage7_results/regression']
    for folder in folders:
        path=Path(folder)/f'{P.case}_d{P.d}_{P.correlation}_{seed}.npz'
        if path.exists():
            with np.load(path) as f:
                if np.array_equal(x,f['x']) and np.array_equal(TALL,f['t']):
                    return f['Y'],f['U'],folder
    if P.case in ('F3','F5'):
        a,b=zip(*(conditional_collective(P,x,t,2**power,8,976501) for t in TALL))
        return np.column_stack(a),np.column_stack(b),f'collective {2**power}x8'
    Y,U,k=reference_grid(P,x,TALL,2**power,8,976501);return Y,U,k

def study(P,seed,args):
    n=args.points;cfg=SimpleNamespace(switch_order=32,switch_factors=8,switch_pool='dual')
    start=time.perf_counter()
    x,w=sample(P,n,seed,args.sampling);xv=states(P.d,args.validation,seed+100000);xg=states(P.d,args.greek_points,seed+300000) if args.greek_points else None;xs=states(P.d,128,seed+200000)
    h=P.payoff(x);hs=P.payoff(xs)
    sample_sec=time.perf_counter()-start
    def mk(x):return bank(P,x,cfg)
    def ext(x):return short_features(P,x)
    (V,L,_),bt=timed(mk,x);(Vs,Ls,_),bs=timed(mk,xs);(VV,LL,_),bv=timed(mk,xv)
    (A,D,_),et=timed(ext,x);(As,Ds,_),es=timed(ext,xs);(Av,Dv,_),ev=timed(ext,xv)
    VX,LX=np.column_stack((V,A)),np.column_stack((L,D));VS,LS=np.column_stack((Vs,As)),np.column_stack((Ls,Ds));Vv,Lv=np.column_stack((VV,Av)),np.column_stack((LL,Dv))
    (B,_),s0=timed(repeated,V,L,w,h,Vs,Ls,hs,SHIFTS,3)
    (BX,_),sx=timed(repeated,VX,LX,w,h,VS,LS,hs,tuple(np.r_[SHIFTS,4096.,16384.]),3)
    F=None;ft=0.;diags=[]
    if P.case!='F4':(F,diags),ft=timed(force_actions,VX,LX,w,P,x,VS,LS,xs)
    tt=np.unique(np.r_[TALL,GT]);jout=np.searchsorted(tt,TALL);jg=np.searchsorted(tt,GT)
    lift=liftv=liftg=None;lt=lvt=0.
    if P.case!="F4":
        lift,lt=timed(LocalLift,P,x);liftv,lvt=timed(LocalLift,P,xv);liftg=LocalLift(P,xg) if xg is not None else None
    rows=[];entries=[];greek_entries={}
    # Matched Stage 7 baseline, temporal-only ablation, and short actions.
    def go(label,train,val,action,cap,mesh,forced=False,action_sec=0.,extended=False):
        va,la=train;vb,lb=val
        C,ct=timed(compress,va,la,w,cap,action)
        st=time.perf_counter()
        q0=np.zeros(n) if forced else h
        Ffun=None if not forced else lambda t:-lift.fields(t)[1]
        Z,DZ,meta=solve_forced(va@C,la@C,w,q0,tt,6,mesh8(mesh),Ffun)
        rt=time.perf_counter()-st
        st=time.perf_counter();phi=vb@C;pred=phi@Z[:,jout];res=phi@DZ[:,jout]+lb@C@Z[:,jout]
        if forced:
            ell,R=liftv.fields(TALL);pred+=ell;res+=R
        evaltime=time.perf_counter()-st
        off=sample_sec+bt+bs+(et+es if extended else 0)+action_sec+ct+rt+(lt if forced else 0)
        online=bv+(ev if extended else 0)+evaltime+(lvt if forced else 0)
        row=dict(case=P.case,d=P.d,seed=seed,sampling=args.sampling,method=label,rank=C.shape[1],mesh=mesh,slabs=len(mesh8(mesh))-1,
            lifted=forced,points=n,validation=len(xv),raw_bank=va.shape[1],factorizations=meta['factorizations'],
            bank_seconds=bt+bs+(et+es if extended else 0),shift_seconds=action_sec,compression_seconds=ct,recovery_seconds=rt,
            offline_seconds=off,online_seconds=online,total_seconds=off+online)
        print(P.case,seed,label,'rank',C.shape[1],'sec',round(row['total_seconds'],3),flush=True)
        entries.append((row,pred,phi,res,C,Z[:,jg],extended,forced))
    base=(V,L);basev=(VV,LL);ex=(VX,LX);exv=(Vv,Lv)
    go('baseline18',base,basev,B,18,'uniform',action_sec=s0)
    go('graded18',base,basev,B,18,'dyadic',action_sec=s0)
    go('short24',ex,exv,BX,24,'dyadic',action_sec=sx,extended=True)
    if lift:
        go('lift18',base,basev,B,18,'uniform',True,s0)
        go('lift_graded18',base,basev,B,18,'dyadic',True,s0)
        go('lift_force24',ex,exv,np.column_stack((BX,F)),24,'dyadic',True,sx+ft,True)
        go('lift_force36',ex,exv,np.column_stack((BX,F)),36,'dyadic',True,sx+ft,True)
        # Independent source-only correction directions vs price actions.
        go('lift_force_only',ex,exv,F,24,'dyadic',True,ft,True)
        (ell,R),le=timed(liftv.fields,TALL);entries.append((dict(case=P.case,d=P.d,seed=seed,sampling=args.sampling,method='lift_only',rank=0,mesh='none',lifted=True,
            points=n,validation=len(xv),offline_seconds=0.,online_seconds=lvt+le,total_seconds=lvt+le),ell,None,R,None,None,False,True))
    # Evaluate spatial Greeks without any reference, analytic lift plus FD correction.
    assets=([0,P.d-1] if P.case=="F5" else [0]) if xg is not None else []
    if assets:(G0,_,_),_=timed(mk,xg);H0=ext(xg)[0]
    hv=args.step
    for i in assets:
        e=np.zeros(P.d);e[i]=hv
        Gp=mk(xg+e)[0];Gm=mk(xg-e)[0];Hp=ext(xg+e)[0];Hm=ext(xg-e)[0]
        for row,_,_,_,C,Z,extended,forced in entries:
            if C is None:g=np.zeros((len(xg),len(GT),2))
            else:
                coef=C@Z
                vv,pp,mm=(np.column_stack((G0,H0)),np.column_stack((Gp,Hp)),np.column_stack((Gm,Hm))) if extended else (G0,Gp,Gm)
                b,ap,am=vv@coef,pp@coef,mm@coef;S=np.exp(xg[:,i,None])
                dx=(ap-am)/(2*hv);dxx=(ap+am-2*b)/hv**2
                g=np.stack((dx/S,(dxx-dx)/(S*S)),axis=-1)
            if forced:g+=liftg.greeks(GT,i)
            greek_entries[(row['method'],i)]=g
    # Predictions frozen. Reference Greeks use independent collective or true factor quadrature.
    Y,U,kind=load_price_ref(P,xv,seed,args.refpower)
    gref={};gunc={}
    for i in assets:
        vals=[]
        for t in GT:
            if P.case in ('F3','F5'):q=conditional_collective(P,xg,t,2**args.greek_power,8,seed=976001,asset=i)
            else:q=reference_greeks(P,xg,t,i,args.greek_power,8)
            vals.append(q)
        gref[i],gunc[i]=(np.stack(z,axis=1) for z in zip(*vals))
    preds={};grows=[]
    audit=Path('stage7_results/audit100')/f'{P.case}_d{P.d}_{P.correlation}_{seed}.npz'
    YA=None
    if audit.exists():
        with np.load(audit) as f:
            if np.array_equal(f['x'],xv):YA,UA,ta=f['Y'],f['U'],f['t']
    for row,pred,phi,res,C,Z,ex,forced in entries:
        # For lifted trial spaces, projection of y-ell, not y itself,
        # into the correction basis and normalization by full price RMS.
        if forced and phi is not None:
            j=np.searchsorted(TALL,TIMES[1:]);ell=liftv.fields(TALL)[0]
            den=max(rms(Y[:,j]),1e-300);Q,s,_=np.linalg.svd(phi,full_matrices=False);Q=Q[:,s>s[0]*1e-11]
            proj=Q@(Q.T@(Y[:,j]-ell[:,j]));pe=rms(proj+ell[:,j]-Y[:,j])/den
            gap=rms(pred[:,j]-ell[:,j]-proj)/den
            err=evaluate(Y,U,pred,None,None);err.update(projection_rms=pe,recovery_gap=gap,projection_rank=Q.shape[1],
                pythagorean_defect=abs(err['relative_rms']**2-pe**2-gap**2)/max(err['relative_rms']**2,1e-300),residual_rms=rms(res[:,j])/den)
        else:err=evaluate(Y,U,pred,phi,res if phi is not None else None)
        if YA is not None:
            k=np.searchsorted(TALL,ta);err.update(fine_audit_rms=rms(pred[:,k]-YA)/rms(YA),fine_reference_uncertainty=rms(UA)/rms(YA))
        row.update(err,reference_kind=kind,status='ok' if np.isfinite(pred).all() else 'nonfinite')
        rows.append(row);preds[row['method']]=pred
        print(P.case,seed,row['method'],'price RMS',row['relative_rms'],'near',row['near_rms'],flush=True)
        for i in assets:
            gp=greek_entries[(row['method'],i)];gr=gref[i];gu=gunc[i]
            for k,t in enumerate(GT):
                den=np.sqrt(np.mean(gr[:,k]**2,axis=0));e=np.sqrt(np.mean((gr[:,k]-gp[:,k])**2,axis=0))/np.maximum(den,1e-300)
                un=np.sqrt(np.mean(gu[:,k]**2,axis=0))/np.maximum(den,1e-300)
                grows.append(dict(case=P.case,d=P.d,seed=seed,method=row['method'],asset=i,tau=t,delta_relative_rms=e[0],gamma_relative_rms=e[1],
                            delta_reference_uncertainty=un[0],gamma_reference_uncertainty=un[1]))
    stem=f'{P.case}_d{P.d}_{seed}'
    np.savez_compressed(args.output/f'{stem}.npz',x=xv,t=TALL,Y=Y,U=U,**preds)
    if assets:np.savez_compressed(args.output/f'greeks_{stem}.npz',x=xg,t=GT,**{f'Y_a{i}':v for i,v in gref.items()},**{f'U_a{i}':v for i,v in gunc.items()},
                        **{f'{m}_a{i}':v for (m,i),v in greek_entries.items()})
    return rows,grows,[dict(case=P.case,d=P.d,seed=seed,**r) for r in diags]

def main():
    p=argparse.ArgumentParser();p.add_argument('--cases',nargs='+',default=['F5']);p.add_argument('--dim',type=int,default=8);p.add_argument('--seeds',nargs='+',type=int,default=[42,142,242])
    p.add_argument('--points',type=int,default=4096);p.add_argument('--validation',type=int,default=256);p.add_argument('--greek-points',type=int,default=64)
    p.add_argument('--refpower',type=int,default=15);p.add_argument('--greek-power',type=int,default=14);p.add_argument('--step',type=float,default=2e-4)
    p.add_argument('--sampling',choices=['uniform','interface','transport'],default='uniform');p.add_argument('--output',type=Path,default=Path('stage8_results/lift'));a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    (a.output/'settings.json').write_text(json.dumps(vars(a),default=str,indent=2));rows=[];greeks=[];diag=[]
    for case in a.cases:
        for seed in a.seeds:
            r,g,d=study(Model(case,1 if case=='F1' else a.dim),seed,a);rows+=r;greeks+=g;diag+=d
            write_csv(a.output/'records.csv',rows);write_csv(a.output/'greeks.csv',greeks);write_csv(a.output/'force_defects.csv',diag)
if __name__=='__main__':main()
