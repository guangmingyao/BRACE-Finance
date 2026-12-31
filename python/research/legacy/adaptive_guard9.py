"""Stage 9 guarded adaptation: defensive shrinkage and pre-reference rejection.
Compare matched budgets, a larger budget fallback and strong direct pricing.
All proposal, rank and ridge decisions see only known payoff, PDE residual,
and model-derived price bounds, not price or Greek references.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,json,time
from pathlib import Path
import numpy as np
from models import Model,states
from grouped7 import grouped_bank
from enrich6 import repeated,compress,SHIFTS
from recovery8 import mesh8,quadrature_grid,solve_forced
from stable9 import solve9
from adaptive8 import draw,adapt,FIXED,mixture_weight,allocate
from sampling5 import sample
from bounds9 import bounds,metrics
from run_stage6 import TALL,evaluate,write_csv,rms
from run_stage7 import timed
from run_lift8 import load_price_ref
from collective7 import conditional_collective

def study(P,seed,args):
    n=args.points;p=args.pilot
    xs=states(P.d,128,seed+200000);xv=states(P.d,args.validation,seed+100000)
    (Vs,Ls,_),ss=timed(grouped_bank,P,xs);hs=P.payoff(xs)
    (Vv,Lv,_),ev=timed(grouped_bank,P,xv)
    # Separate guard groups: uniform mu and transported broad state law.
    xu=states(P.d,128,seed+600000);xt,_=sample(P,128,seed+700000,'transport')
    (Vu,Lu,_),us=timed(grouped_bank,P,xu);(Vt,Lt,_),ts=timed(grouped_bank,P,xt)
    scale=max(rms(P.payoff(xt)),1e-4)
    qt,qw=quadrature_grid(mesh8(),7);tt=np.unique(np.r_[TALL,qt]);jq=np.searchsorted(tt,qt);jo=np.searchsorted(tt,TALL)
    lo_u,hi_u=bounds(P,xu,TALL);lo_t,hi_t=bounds(P,xt,TALL)
    entries=[];cand=[];allocs=[]
    def bank_and_actions(x,w):
        (V,L,_),bt=timed(grouped_bank,P,x);h=P.payoff(x)
        (B,_),at=timed(repeated,V,L,w,h,Vs,Ls,hs,SHIFTS,3)
        return V,L,h,B,bt+at
    def recover(V,L,w,h,B,rank=18,ridge=0.):
        C,ct=timed(compress,V,L,w,rank,B)
        st=time.perf_counter()
        if ridge==0:
            Z,DZ,meta=solve_forced(V@C,L@C,w,h,tt)
        else:
            Z,DZ,meta=solve9(V@C,L@C,w,h,tt,mesh=mesh8(),ridge=ridge)
        return C,Z,DZ,ct+time.perf_counter()-st
    st=time.perf_counter();xp,wp,_=draw(P,p,seed+1000000)
    V,L,h,B,_=bank_and_actions(xp,wp);Cp,Zp,Dp,_=recover(V,L,wp,h,B)
    xa,wa,_=draw(P,p,seed+2000000);Va,La,_=grouped_bank(P,xa);Pa,Da=Va@Cp,La@Cp
    F=(Pa@Zp[:,0]-P.payoff(xa))**2+((Pa@Dp[:,jq]+Da@Zp[:,jq])**2)@qw
    aa,diag=adapt(P,xa,wa,F);shrink=allocate(.5*aa+.5*FIXED)/32.
    pilot_sec=time.perf_counter()-st
    # Audit second-moment improvement on an independent sample, never used to fit.
    xx,ww,_=draw(P,max(1024,p),seed+5000000);Va,La,_=grouped_bank(P,xx);Pa,Da=Va@Cp,La@Cp
    G=(Pa@Zp[:,0]-P.payoff(xx))**2+((Pa@Dp[:,jq]+Da@Zp[:,jq])**2)@qw
    sm=[float(np.mean(ww*G**2*mixture_weight(P,xx,q))) for q in (FIXED,aa,shrink)]
    allocs.append(dict(case=P.case,d=P.d,seed=seed,**diag,shrink_allocated=json.dumps(shrink.tolist()),pilot_seconds=pilot_sec,
                       independent_fixed=sm[0],independent_raw=sm[1],independent_shrink=sm[2]))
    print(P.d,seed,'shrink',shrink,'audit ratio',sm[2]/max(sm[0],1e-300),flush=True)
    def candidate(tag,x,w,V,L,h,B,rank,ridge):
        C,Z,DZ,secs=recover(V,L,w,h,B,rank,ridge)
        st=time.perf_counter()
        def score(Vx,Lx,x,lo,hi):
            phi=Vx@C;R=phi@DZ[:,jq]+Lx@C@Z[:,jq]
            ini=phi@Z[:,0]-P.payoff(x)
            eta=float(np.sqrt(np.mean(ini**2+(R**2)@qw)))
            pred=phi@Z[:,jo]
            # Model bound violation (known) and gross instability guard.
            violation=float(np.maximum(np.maximum(lo-pred,pred-hi),0).max())
            finite=np.isfinite(pred).all() and np.isfinite(eta)
            return eta,violation,bool(finite)
        eu,bu,fu=score(Vu,Lu,xu,lo_u,hi_u);et,bt,ft=score(Vt,Lt,xt,lo_t,hi_t)
        # Reject only gross instability; the score chooses among admissible
        # candidates. No fitted-price, projection or validation error used.
        eta=max(eu,et)/scale;violation=max(bu,bt)/max(1.,float(hi_t.max()))
        acceptable=bool(fu and ft and eta<=0.25 and violation<=0.05)
        secs+=time.perf_counter()-st
        row=dict(case=P.case,d=P.d,seed=seed,family=tag,rank=rank,ridge=ridge,score=eta,uniform_residual=eu,transport_residual=et,
                 normalized_bound_violation=violation,admissible=acceptable,fit_seconds=secs)
        cand.append(row)
        return row,C,Z,DZ
    def family(tag,N,kind,alpha=None,tune=True,pilot=False):
        st=time.perf_counter()
        if kind=='mixture':x,w,actual=draw(P,N,seed+3000000,alpha)
        else:x,w=sample(P,N,seed,kind);actual=None
        sampling=time.perf_counter()-st
        V,L,h,B,base=bank_and_actions(x,w)
        options=[(18,0.)] if not tune else [(18,0.),(12,0.),(15,0.),(18,.01),(18,.1)]
        a=[candidate(tag,x,w,V,L,h,B,r,k) for r,k in options]
        valid=[z for z in a if z[0]['admissible']]
        # If no candidate passes, expose explicit rejection, not a claim
        # that the least-bad solution is stable. Keep it for diagnostic.
        chosen=min(valid if valid else a,key=lambda z:z[0]['score'])
        r,C,Z,DZ=chosen
        st=time.perf_counter();phi=Vv@C;pred=phi@Z[:,jo];res=phi@DZ[:,jo]+Lv@C@Z[:,jo];online=ev+time.perf_counter()-st
        off=ss+us+ts+sampling+base+sum(q[0]['fit_seconds'] for q in a)+(pilot_sec if pilot else 0.)
        row=dict(case=P.case,d=P.d,seed=seed,method=tag,points=N,pilot_points=2*p if pilot else 0,
                 total_training_points=N+(2*p if pilot else 0),rank=r['rank'],ridge=r['ridge'],
                 selection_score=r['score'],admissible=r['admissible'],candidates=len(a),weight_max=float(w.max()),
                 offline_seconds=off,online_seconds=online,total_seconds=off+online,validation=len(xv),selection=384,
                 allocation='' if actual is None else json.dumps(actual.tolist()))
        entries.append((row,pred,phi,res));print(P.d,seed,tag,'selected',r['rank'],r['ridge'],'score',r['score'],'admissible',r['admissible'],flush=True)
        return entries[-1]
    fixed=family('fixed_interface_2048',n,'interface',tune=False)
    control=family('fixed_mixture_2048',n,'mixture',FIXED,tune=False)
    tuned=family('fixed_mixture_tuned_2048',n,'mixture',FIXED,tune=True)
    naive=family('raw_adaptive_equal_budget',n-2*p,'mixture',aa,tune=False,pilot=True)
    shrunk=family('shrink_equal_budget',n-2*p,'mixture',shrink,tune=False,pilot=True)
    guarded=family('guarded_equal_budget',n-2*p,'mixture',shrink,tune=True,pilot=True)
    # Conservative fallback: both complete schemes are charged (4096 training
    # samples); select using independent score/admissibility, NEVER test price.
    ok=[e for e in [fixed,guarded] if e[0]['admissible']]
    best=min(ok if ok else [fixed,guarded],key=lambda e:e[0]['selection_score'])
    row,pred,phi,res=best;off=guarded[0]['offline_seconds']+fixed[0]['offline_seconds']-(ss+us+ts)
    entries.append((dict(row,method='guarded_with_interface_fallback',selected_from=row['method'],
                         total_training_points=2*n,points=3*n//2,pilot_points=2*p,
                         offline_seconds=off,total_seconds=off+row['online_seconds']),pred,phi,res))
    # Independent direct competitor, identical query workload.
    for pow in args.direct_powers:
        pred,sec=timed(lambda:np.column_stack([conditional_collective(P,xv,t,2**pow,2,seed+800000)[0] for t in TALL]))
        entries.append((dict(case=P.case,d=P.d,seed=seed,method=f'collective_{2**pow}x2',validation=len(xv),offline_seconds=0.,online_seconds=sec,total_seconds=sec),pred,None,None))
    Y,U,kind=load_price_ref(P,xv,seed,15);rows=[];preds={}
    near=np.flatnonzero((TALL>0)&(TALL<=.01));audit=Path('stage7_results/audit100')/f'F5_d{P.d}_equicorrelation_{seed}.npz'
    for row,pred,phi,res in entries:
        row.update(evaluate(Y,U,pred,phi,res),**metrics(P,xv,TALL,pred),near_absolute_rms=rms(pred[:,near]-Y[:,near]),maturity_absolute_rms=rms(pred[:,0]-Y[:,0]),reference_kind=kind)
        if audit.exists():
            with np.load(audit) as f:
                if np.array_equal(xv,f['x']):
                    j=np.searchsorted(TALL,f['t']);row.update(fine_audit_rms=rms(pred[:,j]-f['Y'])/rms(f['Y']),fine_reference_uncertainty=rms(f['U'])/rms(f['Y']))
        row['status']='rejected' if row.get('admissible') is False else 'ok'
        rows.append(row);preds[row['method']]=pred
        print(P.d,seed,row['method'],'price',row['relative_rms'],'status',row['status'],flush=True)
    np.savez_compressed(args.output/f'F5_d{P.d}_{seed}.npz',x=xv,t=TALL,Y=Y,U=U,**preds)
    return rows,cand,allocs

def main():
    p=argparse.ArgumentParser();p.add_argument('--dims',nargs='+',type=int,default=[50,100]);p.add_argument('--seeds',nargs='+',type=int,default=[42,142])
    p.add_argument('--points',type=int,default=2048);p.add_argument('--pilot',type=int,default=512);p.add_argument('--validation',type=int,default=64)
    p.add_argument('--direct-powers',nargs='+',type=int,default=[12,14]);p.add_argument('--output',type=Path,default=Path('stage9_results/adaptive'))
    a=p.parse_args()
    if a.points!=4*a.pilot:raise ValueError('budget design requires points=4*pilot')
    a.output.mkdir(parents=True,exist_ok=True);(a.output/'settings.json').write_text(json.dumps(vars(a),default=str,indent=2))
    rows=[];cand=[];alloc=[]
    for d in a.dims:
        for seed in a.seeds:
            r,c,q=study(Model('F5',d),seed,a);rows+=r;cand+=c;alloc+=q
            for l,name in [(rows,'records'),(cand,'candidates'),(alloc,'allocations')]:write_csv(a.output/(name+'.csv'),l)
if __name__=='__main__':main()
