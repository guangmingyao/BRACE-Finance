"""Stage 9 stability and sampled financial bounds; model data only until freeze."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,json,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from models import Model,states,TIMES
from run_stage7 import bank,timed
from run_stage6 import evaluate,TALL,write_csv,rms
from run_lift8 import GT,load_price_ref
from enrich6 import repeated,compress,SHIFTS
from layer8 import short_features
from recovery8 import solve_forced,mesh8,quadrature_grid
from stable9 import solve9,augment_constant
from lift8 import LocalLift
from maxlift9 import MaxLift,source_actions,CachedSource
from perturb9 import PerturbMaxLift
from bounds9 import bounds,metrics
from sampling5 import sample
from stress9 import stress_states
from greeks7 import reference_greeks
from collective7 import conditional_collective
from max8 import maximum_local_quadrature

def study(P,seed,args):
    n=args.points;cfg=SimpleNamespace(switch_order=32,switch_factors=8,switch_pool='dual')
    x,w=sample(P,n,seed,args.sampling);xs=states(P.d,128,seed+200000);xv=states(P.d,args.validation,seed+100000)
    xc,_=sample(P,args.guards,seed+400000,'interface-tie' if P.case=='F4' else 'interface')
    # Additional independent stress grid is neither fitted nor used for reference-blind selection.
    xq=stress_states(P,args.stress_points,seed+790000) if args.stress_points else None
    xg=states(P.d,args.greek_points,seed+300000) if args.greek_points else None
    def raw(x):
        V,L,names=bank(P,x,cfg);A,B,_=short_features(P,x)
        return np.column_stack((V,A,np.ones(len(x)))),np.column_stack((L,B,np.full(len(x),P.r))),V.shape[1]
    (V,L,base_n),bt=timed(raw,x);(Vs,Ls,_),bs=timed(raw,xs);(Vv,Lv,_),bv=timed(raw,xv);(Vc,Lc,_),bc=timed(raw,xc)
    W=w;h=P.payoff(x);hs=P.payoff(xs)
    # Reproduce Stage 8 short and lifted action banks exactly before adding the explicit constant.
    (BX,di),at=timed(repeated,V[:,:-1],L[:,:-1],W,h,Vs[:,:-1],Ls[:,:-1],hs,tuple(np.r_[SHIFTS,4096.,16384.]),3)
    mk=(lambda y:(PerturbMaxLift if args.perturb else MaxLift)(P,y,args.max_order)) if P.case=='F4' else (lambda y:LocalLift(P,y))
    lift,lts=timed(mk,x);lifts=mk(xs);liftv=mk(xv);liftc=mk(xc)
    (F,diags),ft=timed(source_actions,V[:,:-1],L[:,:-1],W,lift,Vs[:,:-1],Ls[:,:-1],lifts)
    C0,ct=timed(compress,V[:,:-1],L[:,:-1],W,36,np.column_stack((BX,F)))
    C=np.vstack((C0,np.zeros(C0.shape[1])))
    (Ca,repair),cat=timed(augment_constant,V,L,W,C0,P.r)
    mesh=mesh8('dyadic');qt,qw=quadrature_grid(mesh,7);tt=np.unique(np.r_[TALL,GT,qt]);jo=np.searchsorted(tt,TALL);jg=np.searchsorted(tt,GT);jq=np.searchsorted(tt,qt)
    source= lambda t:-lift.fields(t)[1];cache_sec=0.;source_diag=[]
    if P.case=='F4':
        source,cache_sec=timed(CachedSource,lift,mesh,args.source_order)
        ats=np.geomspace(.000003,1.,17);au=source.audit(ats)
        source_diag=[dict(case=P.case,d=P.d,seed=seed,tau=t,relative_error=e) for t,e in zip(ats,au)]
        print('source audit',seed,'max',float(au.max()),'cache sec',cache_sec,flush=True)
    # Known lift data; guard values cached at deterministic slab nodes.
    st=time.perf_counter();ellv,Rv=liftv.fields(TALL);ellv_sec=time.perf_counter()-st
    st=time.perf_counter();ells,Rs=lifts.fields(qt);e0s=lifts.fields([0])[0][:,0];score_lift_sec=time.perf_counter()-st
    # Separate training constraint precomputation costs; exact values (not clipped).
    st=time.perf_counter();cg=(mesh[:-1,None]+np.diff(mesh)[:,None]*np.array([.25,.5,.75,1.])).ravel();cg=np.unique(np.r_[0.,cg])
    ec=liftc.values(cg) if P.case=='F4' else liftc.fields(cg)[0]
    low,up=bounds(P,xc,cg);cinit=time.perf_counter()-st
    def guard_ell(t):return ec[:,np.searchsorted(cg,t)]
    def guard_bounds(t,positive=False):
        j=np.searchsorted(cg,t)
        return (np.zeros_like(low[:,j]) if positive else low[:,j]),up[:,j]
    rows=[];entries=[];slabrows=[]
    def go(label,cc,forced,mode=None,ridge=0.,aug=False,other_compression=0.):
        if forced:base_at=at+ft;comp=ct+(cat if aug else 0);cache=cache_sec+lts
        else:base_at=at;comp=other_compression;cache=0.
        st=time.perf_counter()
        if mode:
            z,dz,meta=solve9(V@cc,L@cc,W,np.zeros(n) if forced else h,tt,mesh=mesh,Ffun=source if forced else None,ridge=ridge,
                guard=Vc@cc,boundsfun=lambda t:guard_bounds(t,mode=='positive'),ellfun=guard_ell if forced else None,
                mode=mode,tol=args.tol,repair=repair if mode!='box' else None,max_outer=args.max_outer)
        else:
            z,dz,meta=solve9(V@cc,L@cc,W,np.zeros(n) if forced else h,tt,mesh=mesh,Ffun=source if forced else None,ridge=ridge)
        rt=time.perf_counter()-st
        st=time.perf_counter();phi=Vv@cc;pred=phi@z[:,jo];R=phi@dz[:,jo]+Lv@cc@z[:,jo]
        if forced:pred+=ellv;R+=Rv
        online=bv+time.perf_counter()-st+(ellv_sec if forced else 0)
        st=time.perf_counter();ps=Vs@cc;rs=ps@dz[:,jq]+Ls@cc@z[:,jq];ini=ps@z[:,0]-hs
        if forced:rs+=Rs;ini+=e0s
        score=float(np.sqrt(np.mean(ini**2+(rs**2)@qw)))
        scoresec=time.perf_counter()-st
        off=bt+bs+base_at+comp+rt+cache+scoresec+(score_lift_sec if forced else 0)+(bc+cinit if mode else 0)
        row=dict(case=P.case,d=P.d,seed=seed,sampling=args.sampling,method=label,lifted=forced,rank=cc.shape[1],ridge=ridge,constraints=mode or 'none',
            points=n,guards=len(xc) if mode else 0,validation=len(xv),offline_seconds=off,online_seconds=online,total_seconds=off+online,
            bank_seconds=bt+bs+(bc if mode else 0),action_seconds=base_at,compression_seconds=comp,recovery_seconds=rt,
            source_cache_seconds=cache_sec if forced else 0.,guard_setup_seconds=cinit if mode else 0.,
            guard_initial_violation=meta['initial_violation'],guard_max_violation=meta['guard_max_violation'],guard_raw_violation=meta['guard_raw_violation'],
            failed_slabs=meta['failed_slabs'],repair_total=meta['repair_total'],active_iterations=meta['active_iterations'],
            independent_residual_score=score,unknowns=meta['unknowns'])
        entries.append((row,pred,phi,R,cc,z[:,jg],forced,z[:,jo]))
        if mode:slabrows.extend(dict(case=P.case,d=P.d,seed=seed,method=label,**r) for r in meta['slabs'])
        print(P.case,P.d,seed,label,'res score',score,'sec',round(off+online,2),'guard worst',meta['guard_max_violation'],flush=True)
    if P.case=='F4':
        Cshort,cst=timed(compress,V[:,:-1],L[:,:-1],W,24,BX);go('short24',np.vstack((Cshort,np.zeros(Cshort.shape[1]))),False,other_compression=cst)
    go('lift36',C,True)
    go('lift37_constant',Ca,True,aug=True)
    if not args.compact:go('ridge37',Ca,True,ridge=args.ridge,aug=True)
    go('positive37',Ca,True,'positive',aug=True)
    go('lower37',Ca,True,'lower',aug=True)
    if not args.skip_box and not args.compact:go('box37',Ca,True,'box',aug=True)
    # Predict on independent stress states and Greek states before loading references.
    greek_entries={};stress_prices={}
    if xq is not None:
        Vq,Lq,_=raw(xq);lq=mk(xq);eq=lq.fields(TALL)[0]
        for row,_,_,_,cc,_,forced,zout in entries:stress_prices[row['method']]=Vq@cc@zout+(eq if forced else 0.)
    def greeks_for(xx,tag):
        if xx is None:return
        B=raw(xx)[0];ll=mk(xx);assets=[0,P.d-1] if P.case=='F5' else [0]
        for i in assets:
            e=np.zeros(P.d);e[i]=args.step
            ap=raw(xx+e)[0];am=raw(xx-e)[0];S=np.exp(xx[:,i,None]);lg=ll.greeks(GT,i)
            for row,_,_,_,cc,z,forced,_ in entries:
                coef=cc@z;b=B@coef
                dx=(ap@coef-am@coef)/(2*args.step);dxx=(ap@coef+am@coef-2*b)/args.step**2
                a=np.stack((dx/S,(dxx-dx)/S**2),axis=-1)+(lg if forced else 0)
                greek_entries[tag,row['method'],i]=a
    greeks_for(xg,'frozen');greeks_for(xq,'stress')
    # Freeze predictions. Load matching inherited independent prices.
    Y,U,kind=load_price_ref(P,xv,seed,args.refpower)
    if P.case=='F4':
        with np.load(Path('stage8_results/max_audit')/f'F4_d{P.d}_{seed}.npz') as f:
            if np.array_equal(f['x'],xv):Y,U,kind=f['Y'],f['U'],'Stage 8 independent local threshold audit'
    Yq=Uq=None
    if xq is not None:
        if P.case=='F4':
            Yq=np.column_stack([maximum_local_quadrature(P,xq,t,64,192) for t in TALL])
            Uq=abs(Yq-np.column_stack([maximum_local_quadrature(P,xq,t,32,96) for t in TALL]))
        elif P.case in ('F3','F5'):
            Yq,Uq=(np.column_stack(z) for z in zip(*(conditional_collective(P,xq,t,2**args.refpower,8,seed+810000) for t in TALL)))
        else:
            from references import reference_grid
            Yq,Uq,_=reference_grid(P,xq,TALL,2**args.refpower,8,seed+810000)
    preds={};grows=[];greekrefs={};strows=[]
    # Use Stage 8 reference Greeks on unchanged frozen grid where possible.
    for tag,xx in [('frozen',xg),('stress',xq)]:
        if xx is None:continue
        assets=[0,P.d-1] if P.case=='F5' else [0]
        gp=Path('stage8_results')/('f4' if P.case=='F4' else 'lift' if P.case=='F5' else 'regression')/f'greeks_{P.case}_d{P.d}_{seed}.npz'
        for i in assets:
            if tag=='frozen' and gp.exists():
                with np.load(gp) as f:
                    if np.array_equal(f['x'],xx) and np.array_equal(f['t'],GT):
                        greekrefs[tag,i]=(f[f'Y_a{i}'],f[f'U_a{i}']);continue
            vals=[conditional_collective(P,xx,t,2**args.greek_power,8,seed+820000,asset=i) if P.case in ('F3','F5') else reference_greeks(P,xx,t,i,args.greek_power,8) for t in GT]
            greekrefs[tag,i]=tuple(np.stack(z,axis=1) for z in zip(*vals))
    for row,pred,phi,R,cc,z,forced,zout in entries:
        j=np.searchsorted(TALL,TIMES[1:]);den=max(rms(Y[:,j]),1e-300)
        el=ellv if forced else np.zeros_like(Y)
        Q,s,_=np.linalg.svd(phi,full_matrices=False);Q=Q[:,s>s[0]*1e-11]
        proj=Q@(Q.T@(Y[:,j]-el[:,j]));pe=rms(proj+el[:,j]-Y[:,j])/den;gap=rms(pred[:,j]-el[:,j]-proj)/den
        err=evaluate(Y,U,pred)
        err.update(projection_rms=pe,recovery_gap=gap,projection_rank=Q.shape[1],pythagorean_defect=abs(err['relative_rms']**2-pe**2-gap**2)/max(err['relative_rms']**2,1e-300),residual_rms=rms(R[:,j])/den)
        audit=Path('stage7_results/audit100')/f'F5_d{P.d}_equicorrelation_{seed}.npz'
        if P.case=='F5' and audit.exists():
            with np.load(audit) as f:
                if np.array_equal(f['x'],xv):
                    ja=np.searchsorted(TALL,f['t']);err.update(fine_audit_rms=rms(pred[:,ja]-f['Y'])/rms(f['Y']),fine_reference_uncertainty=rms(f['U'])/rms(f['Y']))
        near=np.flatnonzero((TALL>0)&(TALL<=.01))
        row.update(err,**metrics(P,xv,TALL,pred),near_absolute_rms=rms(pred[:,near]-Y[:,near]),maturity_absolute_rms=rms(pred[:,0]-Y[:,0]),
                   reference_kind=kind,status='ok' if row['failed_slabs']==0 else 'guard_infeasible')
        rows.append(row);preds[row['method']]=pred
        print(P.case,P.d,seed,row['method'],'RMS',row['relative_rms'],'near',row['near_rms'],'neg',row['negative_fraction'],'lower RMS',row['lower_rms'],flush=True)
        if Yq is not None:
            pp=stress_prices[row['method']]
            strows.append(dict(case=P.case,d=P.d,seed=seed,method=row['method'],**evaluate(Yq,Uq,pp),**metrics(P,xq,TALL,pp),near_absolute_rms=rms(pp[:,near]-Yq[:,near])))
        for (tag,i),(gr,gu) in greekrefs.items():
            gp=greek_entries[tag,row['method'],i]
            for k,t in enumerate(GT):
                den=np.sqrt(np.mean(gr[:,k]**2,axis=0));ab=np.sqrt(np.mean((gr[:,k]-gp[:,k])**2,axis=0));un=np.sqrt(np.mean(gu[:,k]**2,axis=0))
                rel=ab/np.maximum(den,1e-300);ur=un/np.maximum(den,1e-300)
                grows.append(dict(case=P.case,d=P.d,seed=seed,method=row['method'],grid=tag,asset=i,tau=t,delta_relative_rms=rel[0],gamma_relative_rms=rel[1],
                    delta_absolute_rms=ab[0],gamma_absolute_rms=ab[1],delta_reference_rms=den[0],gamma_reference_rms=den[1],
                    delta_reference_uncertainty=ur[0],gamma_reference_uncertainty=ur[1]))
    stem=f'{P.case}_d{P.d}_{seed}'
    np.savez_compressed(args.output/f'{stem}.npz',x=xv,t=TALL,Y=Y,U=U,ell=ellv,**preds)
    if Yq is not None:np.savez_compressed(args.output/f'stress_{stem}.npz',x=xq,t=TALL,Y=Yq,U=Uq,**stress_prices)
    for tag,xx in [('frozen',xg),('stress',xq)]:
        if xx is not None:
            np.savez_compressed(args.output/f'greeks_{tag}_{stem}.npz',x=xx,t=GT,**{f'Y_a{i}':v[0] for (g,i),v in greekrefs.items() if tag==g},
              **{f'U_a{i}':v[1] for (g,i),v in greekrefs.items() if tag==g},**{f'{m}_a{i}':v for (g,m,i),v in greek_entries.items() if tag==g})
    return rows,grows,strows,slabrows,[dict(case=P.case,d=P.d,seed=seed,**r) for r in diags],source_diag

def main():
    p=argparse.ArgumentParser();p.add_argument('--cases',nargs='+',default=['F5']);p.add_argument('--dim',type=int,default=8);p.add_argument('--seeds',type=int,nargs='+',default=[42,142,242])
    p.add_argument('--points',type=int,default=4096);p.add_argument('--validation',type=int,default=256);p.add_argument('--guards',type=int,default=512)
    p.add_argument('--greek-points',type=int,default=64);p.add_argument('--stress-points',type=int,default=32);p.add_argument('--refpower',type=int,default=15);p.add_argument('--greek-power',type=int,default=14)
    p.add_argument('--step',type=float,default=2e-4);p.add_argument('--max-order',type=int,default=40);p.add_argument('--source-order',type=int,default=6)
    p.add_argument('--ridge',type=float,default=.001);p.add_argument('--tol',type=float,default=1e-10);p.add_argument('--max-outer',type=int,default=8);p.add_argument('--skip-box',action='store_true')
    p.add_argument('--perturb',action='store_true');p.add_argument('--compact',action='store_true');p.add_argument('--sampling',choices=['uniform','interface','transport'],default='uniform');p.add_argument('--output',type=Path,default=Path('stage9_results/main'));a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True);(a.output/'settings.json').write_text(json.dumps(vars(a),default=str,indent=2))
    allrows=[[] for _ in range(6)]
    for c in a.cases:
        for seed in a.seeds:
            rr=study(Model(c,1 if c=='F1' else a.dim),seed,a)
            for l,r,name in zip(allrows,rr,['records','greeks','stress','slabs','source_defects','source_interpolation']):l.extend(r);write_csv(a.output/(name+'.csv'),l)
if __name__=='__main__':main()
