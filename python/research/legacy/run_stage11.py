"""Stage 11 local budgeted recoveries and reference-blind global convex screening.
Independent references are read only after all predictions freeze.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,json,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy import linalg as la
from models import Model,states,TIMES
from run_stage7 import bank,timed
from run_stage6 import evaluate,TALL,write_csv,rms
from run_lift8 import GT,load_price_ref
from enrich6 import repeated,compress,SHIFTS
from layer8 import short_features
from recovery8 import mesh8,quadrature_grid
from stable9 import solve9,augment_constant
from maxlift9 import MaxLift,source_actions,CachedSource
from lift8 import LocalLift
from bounds9 import bounds,metrics
from sampling5 import sample
from stress9 import stress_states
from diag10 import raw_diag,anchors
from shape10 import ConstraintData,lift_greeks,shape_metrics,spot_derivatives
from recover10 import solve10,time_cache,DENSE,AUDIT
from recover11 import solve11
from mix11 import shape_gaps,normalized_gaps,residual_gram,select11,shape_objective,coverage_gaps
from paper1_core import time_basis
from paper1_core import svd_basis
from collective7 import conditional_collective
from greeks7 import reference_greeks

def aset(P):
    return list(range(P.d)) if P.d<=8 else sorted(set([0,P.d//2-1,P.d//2,P.d-1]))
def audit_assets(P):
    return aset(P) if P.d<=8 else sorted(set(aset(P)+[1,P.d//2+1]))
def pad(C,n):return np.vstack((C,np.zeros((n-C.shape[0],C.shape[1]))))

def study(P,seed,args):
    study_start=time.perf_counter();n=args.points;ix=aset(P);ia=audit_assets(P);cfg=SimpleNamespace(switch_order=32,switch_factors=8,switch_pool='dual')
    x,w=sample(P,n,seed,args.sampling);xs=states(P.d,128,seed+200000);xv=states(P.d,args.validation,seed+100000)
    xp,_=sample(P,args.price_guards,seed+400000,'interface-tie' if P.case=='F4' else 'interface')
    xh,_=sample(P,args.shape_guards,seed+430000,'interface-tie' if P.case=='F4' else 'interface')
    xh2,_=sample(P,args.shape_guards,seed+431000,'interface-tie' if P.case=='F4' else 'interface')
    xh=np.vstack((xh,xh2))
    xt,_=sample(P,128,seed+210000,'transport')
    xsel,_=sample(P,128,seed+440000,'interface-tie' if P.case=='F4' else 'interface')
    xg=states(P.d,args.greek_points,seed+300000) if args.greek_points else None
    xq=stress_states(P,args.stress_points,seed+790000) if args.stress_points else None
    def raw(x):
        V,L,_=bank(P,x,cfg);A,B,_=short_features(P,x);v=np.column_stack((V,A,np.ones(len(x))));l=np.column_stack((L,B,np.full(len(x),P.r)))
        return v,l
    def full(x):
        v,l=raw(x);a,b,_,_=anchors(P,x,ix);return np.column_stack((v,a)),np.column_stack((l,b))
    def diffs(x,assets):
        v,d,h=raw_diag(P,x,assets);a,b,ad,ah=anchors_cross(P,x,ix,assets)
        return np.column_stack((v,a)),np.concatenate((d,ad),axis=2),np.concatenate((h,ah),axis=2)
    # Anchor column order independent of requested derivative subset.
    def anchors_cross(P,x,chosen,assets):
        union=sorted(set(chosen+assets));v,l,d,h=anchors(P,x,union)
        j=[union.index(i) for i in assets];k=[2*union.index(i)+m for i in chosen for m in (0,1)]
        return v[:,k],l[:,k],d[:,j][:,:,k],h[:,j][:,:,k]
    (V,L),bt=timed(raw,x);(Vs,Ls),bs=timed(raw,xs);(Vv,Lv),bv=timed(raw,xv);(Vp,Lp),bp=timed(raw,xp)
    h=P.payoff(x);hs=P.payoff(xs)
    (BX,_),at=timed(repeated,V[:,:-1],L[:,:-1],w,h,Vs[:,:-1],Ls[:,:-1],hs,tuple(np.r_[SHIFTS,4096.,16384.]),3)
    mk=(lambda y:MaxLift(P,y,args.max_order)) if P.case=='F4' else (lambda y:LocalLift(P,y))
    lift=mk(x);lifts=mk(xs);lv=mk(xv);lp=mk(xp);lh=mk(xh)
    (F,source_def),ft=timed(source_actions,V[:,:-1],L[:,:-1],w,lift,Vs[:,:-1],Ls[:,:-1],lifts)
    C0,ct=timed(compress,V[:,:-1],L[:,:-1],w,36,np.column_stack((BX,F)))
    (Ca,repair0),cat=timed(augment_constant,V,L,w,C0,P.r)
    st=time.perf_counter()
    vA,lA,_,_=anchors(P,x,ix);vsA,lsA,_,_=anchors(P,xs,ix);vvA,lvA,_,_=anchors(P,xv,ix);vpA,lpA,_,_=anchors(P,xp,ix)
    VV,LL=np.column_stack((V,vA)),np.column_stack((L,lA));VVS,LLS=np.column_stack((Vs,vsA)),np.column_stack((Ls,lsA))
    VVV,LLV=np.column_stack((Vv,vvA)),np.column_stack((Lv,lvA));VVP=np.column_stack((Vp,vpA))
    B=np.zeros((VV.shape[1],Ca.shape[1]+vA.shape[1]));B[:len(Ca),:Ca.shape[1]]=Ca;B[len(Ca):,Ca.shape[1]:]=np.eye(vA.shape[1])
    C=B@svd_basis(VV@B,LL@B,w,B.shape[1],.03,1e-12)
    target=np.zeros(VV.shape[1]);target[V.shape[1]-1]=1.;repair=la.lstsq(C,target,cond=1e-12)[0]
    if np.max(abs(VVP@C@repair-1))>1e-8:repair=la.lstsq(VV@C,np.ones(n),cond=1e-12)[0]
    anchor_sec=time.perf_counter()-st
    mesh=mesh8('dyadic');qt,qw=quadrature_grid(mesh,7);tt=np.unique(np.r_[TALL,GT,qt]);jo=np.searchsorted(tt,TALL);jg=np.searchsorted(tt,GT);jq=np.searchsorted(tt,qt)
    source=lambda t:-lift.fields(t)[1];source_sec=0.;source_audit=[]
    if P.case=='F4':
        source,source_sec=timed(CachedSource,lift,mesh,args.source_order)
        ats=np.geomspace(.000003,1.,17);err=source.audit(ats)
        source_audit=[dict(case=P.case,d=P.d,seed=seed,tau=t,relative_error=e) for t,e in zip(ats,err)]
    (eV,RV),lve=timed(lv.fields,TALL);(es,rs),lse=timed(lifts.fields,qt)
    (vh,dh,hh),dgsec=timed(diffs,xh,ix);D=dh@C;H=hh@C
    # Guard matrices share the enriched trial span, independent from validation.
    cache=time_cache(mesh)
    dataall,ds=timed(ConstraintData,P,xp,VVP@C,lp,xh,D,H,lh,ix,cache)
    # Exact nested fixed 64/expanded 128 state pool. All price rows identical.
    import copy
    data=copy.copy(dataall);indices=[np.flatnonzero(dataall.groups==0)]
    for k in (1,2,3):
        indices.append(np.flatnonzero(dataall.groups==k)[:args.shape_guards*len(ix)])
    idx=np.concatenate(indices);data.A=dataall.A[idx];data.b=dataall.b[idx];data.groups=dataall.groups[idx]
    # Cost charged conservatively for full pool on fitted candidates.
    (Vt,Lt),tbank=timed(full,xt);lt=mk(xt);(et,rt),tlift=timed(lt.fields,qt)
    (sv,sd,sh),selbank=timed(diffs,xsel,ix);sl=mk(xsel);(eld,elg),sellift=timed(lift_greeks,sl,TALL,ix)
    selC=sd@C;selH=sh@C
    tracks=[];resids=[];tresids=[];gaps=[];methods=[];selection_seconds=0.
    
    # Charge only model-data setup to shape modes (not independent accuracy audit).
    base_off=bt+bs+at+ft+ct+cat+source_sec+lse
    rows=[];entries=[];slablogs=[];trajectories={}
    def finish(label,cc,z,dz,meta,elapsed,aug,extra,shape):
        st=time.perf_counter();phi=VVV@cc;pred=phi@z[:,jo]+eV;R=phi@dz[:,jo]+LLV@cc@z[:,jo]+RV
        online=bv+lve+time.perf_counter()-st
        st=time.perf_counter();ps=VVS@cc;res=ps@dz[:,jq]+LLS@cc@z[:,jq]+rs
        score=float(np.sqrt(np.mean((res*res)@qw)));sc=time.perf_counter()-st
        off=base_off+elapsed+extra+sc
        row=dict(case=P.case,d=P.d,seed=seed,method=label,rank=cc.shape[1],sampling=args.sampling,points=n,
                 price_guards=len(xp),shape_guards=meta.get('shape_guards',args.shape_guards) if shape else 0,shape_assets=json.dumps(ix),validation=len(xv),
                 offline_seconds=off,online_seconds=online,total_seconds=off+online,recovery_seconds=elapsed,
                 basis_seconds=bt+bs,anchor_seconds=anchor_sec if aug else 0.,shape_setup_seconds=dgsec+ds if shape else 0.,
                 independent_residual_score=score,unknowns=meta['unknowns'])
        for k in ('local_budget','accepted_updates','local_cap_failures','local_fallbacks','accepted_full','accepted_diverse','accepted_elastic','max_local_ratio','local_score_ratio','screen_initial','screen_final','screen_ratio','residual_budget','mu_ratio','transport_ratio','opt_success','opt_iterations','fallback','feasible_shrink'):
            if k in meta:row[k]=meta[k]
        if 'trajectory' in meta:
            for k,v in meta['trajectory'].items():
                if k.startswith('qr_') and label!='price_dense':continue
                trajectories[label+'_'+k]=v
        if 'guard_max_shape' in meta:
            for k in ('guard_max_price','guard_max_shape','audit_max_price','audit_max_shape','price_infeasible_slabs','shape_infeasible_slabs','active_rows','repair_sum'):row[k]=meta[k]
            slablogs.extend(dict(case=P.case,d=P.d,seed=seed,method=label,**r) for r in meta['slabs'])
        else:
            row.update(guard_max_price=meta.get('guard_max_violation',0.),price_infeasible_slabs=meta.get('failed_slabs',0))
        entries.append((row,pred,phi,R,cc,z[:,jg],z[:,jo]))
        print(P.case,P.d,seed,label,'rank',cc.shape[1],'score',score,'sec',round(off+online,2),'guard',row.get('guard_max_shape'),flush=True)
    # All new candidates share the exact Stage 10 enriched trial span.
    # Budget-zero reproduces its dense lower-price continuation.
    specs=[('price_dense',0.,data,('diverse','full')),('fixed_diverse',args.local_budget,data,('diverse',)),
           ('fixed_hybrid',args.local_budget,data,('diverse','full')),
           ('pool_hybrid',args.local_budget,dataall,('diverse','full')),
           ('pool_elastic',args.relaxed_budget,dataall,('elastic','diverse','full')),('stage10_dense',-1.,data,())]
    for label,budget,dat,directions in specs:
        st=time.perf_counter()
        if budget<0:
            z,dz,meta=solve10(VV@C,LL@C,w,np.zeros(n),tt,dat,repair,mode='shape_dense',mesh=mesh,Ffun=source,tol=args.tol)
        else:
            z,dz,meta=solve11(VV@C,LL@C,w,np.zeros(n),tt,dat,repair,budget=budget,rounds=args.rounds,per_group=args.per_group,nassets=len(ix),mesh=mesh,Ffun=source,tol=args.tol,directions=directions)
        elapsed=time.perf_counter()-st;meta['shape_guards']=len(xh) if dat is dataall else args.shape_guards
        finish(label,C,z,dz,meta,elapsed,True,anchor_sec+bp+dgsec+ds,True)
        st=time.perf_counter()
        rm=VVS@C@dz[:,jq]+LLS@C@z[:,jq]+rs
        ru=Vt@C@dz[:,jq]+Lt@C@z[:,jq]+rt
        resids.append((rm*np.sqrt(qw[None,:]/len(xs))).ravel())
        tresids.append((ru*np.sqrt(qw[None,:]/len(xt))).ravel())
        ds0,gs0=spot_derivatives(xsel,ix,selC@z[:,jo],selH@z[:,jo]);gaps.append(shape_gaps(P,xsel,TALL,ix,ds0+eld,gs0+elg))
        tracks.append((z,dz,meta['trajectory']));methods.append(label)
        entries[-1][0]['transport_residual_score']=float(la.norm(tresids[-1]))
        selection_seconds+=time.perf_counter()-st
    # Exact residual Gram matrices of the two independent selection quadratures.
    st=time.perf_counter();grams=np.array([residual_gram(resids),residual_gram(tresids)])
    G,scales=normalized_gaps(np.array(gaps));GC,cscale,cweights=coverage_gaps(np.array(gaps),scales)
    allweights=[];infos=[]
    for name,GG in [('global_screened',G),('global_coverage',GC)]:
        ww,info=select11(grams,GG,args.global_budget);allweights.append(ww);infos.append(info)
    np.savez_compressed(args.output/f'screen_{P.case}_d{P.d}_{seed}.npz',methods=np.array(methods),weights=allweights[0],coverage_weights=allweights[1],grams=grams,
       normalized_gaps=G,coverage_gaps=GC,scales=scales,coverage_scales=cscale,coverage_point_weights=cweights,raw_gaps=np.array(gaps))
    for k,ent in enumerate(entries):
        ent[0]['screen_weight']=float(allweights[0][k]);ent[0]['coverage_weight']=float(allweights[1][k]);ent[0]['screen_objective']=shape_objective(G,np.eye(len(methods))[k])[0];ent[0]['coverage_objective']=shape_objective(GC,np.eye(len(methods))[k])[0]
    shared_cost=time.perf_counter()-study_start
    for name,ww,info,GG in zip(('global_screened','global_coverage'),allweights,infos,(G,GC)):
        st=time.perf_counter()
        z=sum(v[0]*q for v,q in zip(tracks,ww));dz=sum(v[1]*q for v,q in zip(tracks,ww))
        tr=dict(mesh=mesh,trace=sum(v[2]['trace']*q for v,q in zip(tracks,ww)),coefficients=sum(v[2]['coefficients']*q for v,q in zip(tracks,ww)))
        # Independent recomputation of price/shape margins for blend on whole pool.
        logs=[];TC,_=time_basis(DENSE,6);TA,_=time_basis(AUDIT,6)
        for j,(l,h) in enumerate(zip(mesh[:-1],mesh[1:])):
            a=tr['trace'][j];c=tr['coefficients'][j];dt=h-l
            rec=dict(slab=j,left=l,right=h)
            for tag,q,T in [('enforced',DENSE,TC),('audit',AUDIT,TA)]:
                gap=dataall.rhs(l+q*dt)-dataall.A@(a[:,None]+c@T.T)
                for g in range(4):
                    v=np.maximum(gap[dataall.groups==g],0)
                    rec[f'{tag}_max_{g}']=float(v.max(initial=0));rec[f'{tag}_fraction_{g}']=float(np.mean(v>args.tol))
            logs.append(rec)
        meta=dict(rank=C.shape[1],unknowns=C.shape[1]*6*(len(mesh)-1),trajectory=tr,slabs=logs,
            guard_max_price=max(q['enforced_max_0'] for q in logs),guard_max_shape=max(q[f'enforced_max_{g}'] for q in logs for g in (1,2,3)),
            audit_max_price=max(q['audit_max_0'] for q in logs),audit_max_shape=max(q[f'audit_max_{g}'] for q in logs for g in (1,2,3)),
            price_infeasible_slabs=sum(q['enforced_max_0']>args.tol for q in logs),shape_infeasible_slabs=sum(max(q[f'enforced_max_{g}'] for g in (1,2,3))>args.tol for q in logs),
            active_rows=sum(e[0]['active_rows'] for e in entries[:len(methods)]),repair_sum=sum(e[0]['repair_sum'] for e in entries[:len(methods)]),shape_guards=len(xh),**info)
        search_total=shared_cost+time.perf_counter()-st
        finish(name,C,z,dz,meta,time.perf_counter()-st,True,anchor_sec+bp+dgsec+ds,True)
        row=entries[-1][0];row['offline_seconds']=search_total;row['total_seconds']=search_total+row['online_seconds']
        row['transport_residual_score']=float(np.sqrt(max(0.,ww@grams[1]@ww)));row['screen_weight']=1.;row['screen_objective']=info['screen_final'];row['screen_weights']=json.dumps(dict(zip(methods,ww.tolist())))
        row['coverage_objective']=shape_objective(GC,ww)[0];row['screen_objective']=shape_objective(G,ww)[0]
        print('GLOBAL',name,P.case,P.d,seed,info,'weights',ww,'full cost',search_total,flush=True)
    # Analytic shape predictions and Greek data; frozen independent grids.
    shapep={};stressp={};greekp={};fdrows=[]
    (_,dv,hv),ades=timed(diffs,xv,ia);ed,eg=lift_greeks(lv,TALL,ia)
    for row,_,_,_,cc,_,zz in entries:
        d,g=spot_derivatives(xv,ia,dv@(cc@zz),hv@(cc@zz));shapep[row['method']]=(d+ed,g+eg)
        row['analytic_shape_eval_seconds']=ades
    for tag,xx in [('frozen',xg),('stress',xq)]:
        if xx is None:continue
        assets=[0,P.d-1] if P.case=='F5' else [0]
        (v,d,h),asec=timed(diffs,xx,assets);ll=mk(xx);ld,lg=lift_greeks(ll,GT,assets);ellq=ll.fields(TALL)[0]
        for row,_,_,_,cc,zg,zz in entries:
            d1,g1=spot_derivatives(xx,assets,d@(cc@zg),h@(cc@zg))
            for ai,i in enumerate(assets):greekp[tag,row['method'],i]=np.stack((d1[:,ai]+ld[:,ai],g1[:,ai]+lg[:,ai]),axis=-1)
            if tag=='stress':stressp[row['method']]=v@cc@zz+ellq
        # Analytic vs Stage 9 centered finite differences on same correction,
        # no reference involved. Compare one asset (last signed asset on F5).
        i=assets[-1];e=np.zeros(P.d);e[i]=args.step
        st=time.perf_counter();vp=full(xx+e)[0];vm=full(xx-e)[0];fdsec=time.perf_counter()-st
        for row,_,_,_,cc,zg,_ in entries:
            coef=cc@zg;b=v@coef;dx=(vp@coef-vm@coef)/(2*args.step);dxx=(vp@coef+vm@coef-2*b)/args.step**2
            S=np.exp(xx[:,i,None]);f=np.stack((dx/S,(dxx-dx)/S**2),axis=-1)+np.stack((ld[:,-1],lg[:,-1]),axis=-1)
            an=greekp[tag,row['method'],i]
            for j,t in enumerate(GT):
                err=np.sqrt(np.mean((f[:,j]-an[:,j])**2,axis=0));den=np.sqrt(np.mean(an[:,j]**2,axis=0))
                fdrows.append(dict(case=P.case,d=P.d,seed=seed,method=row['method'],grid=tag,asset=i,tau=t,
                    delta_fd_abs=err[0],gamma_fd_abs=err[1],delta_fd_rel=err[0]/max(den[0],1e-300),gamma_fd_rel=err[1]/max(den[1],1e-300),
                    analytic_bank_seconds=asec,fd_bank_seconds=fdsec))
    # All numerical predictions frozen. References only from archive or independent truth.
    Y,U,kind=load_price_ref(P,xv,seed,15)
    if P.case=='F4':
        with np.load(Path('stage8_results/max_audit')/f'F4_d8_{seed}.npz') as f:
            if np.array_equal(f['x'],xv):Y,U,kind=f['Y'],f['U'],'Stage 8 local-factor audit'
    folder=Path('stage9_results')/('f4' if P.case=='F4' else 'f5' if P.case=='F5' else 'regression')
    greekrefs={};Yq=Uq=None
    for tag,xx in [('frozen',xg),('stress',xq)]:
        if xx is None:continue
        assets=[0,P.d-1] if P.case=='F5' else [0]
        path=folder/f'greeks_{tag}_{P.case}_d{P.d}_{seed}.npz'
        for i in assets:
            if path.exists():
                with np.load(path) as f:
                    if np.array_equal(f['x'],xx) and np.array_equal(f['t'],GT):greekrefs[tag,i]=(f[f'Y_a{i}'],f[f'U_a{i}']);continue
            vals=[conditional_collective(P,xx,t,2**14,8,seed+820000,asset=i) if P.case in ('F3','F5') else reference_greeks(P,xx,t,i,14,8) for t in GT]
            greekrefs[tag,i]=tuple(np.stack(z,axis=1) for z in zip(*vals))
    if xq is not None:
        with np.load(folder/f'stress_{P.case}_d{P.d}_{seed}.npz') as f:
            assert np.array_equal(f['x'],xq);Yq,Uq=f['Y'],f['U']
    preds={};grows=[];strows=[]
    for row,pred,phi,R,cc,zg,zz in entries:
        m=row['method'];j=np.searchsorted(TALL,TIMES[1:]);den=max(rms(Y[:,j]),1e-300)
        Q,s,_=np.linalg.svd(phi,full_matrices=False);Q=Q[:,s>s[0]*1e-11];proj=Q@(Q.T@(Y[:,j]-eV[:,j]));pe=rms(proj+eV[:,j]-Y[:,j])/den;gap=rms(pred[:,j]-eV[:,j]-proj)/den
        err=evaluate(Y,U,pred);err.update(projection_rms=pe,recovery_gap=gap,projection_rank=Q.shape[1],pythagorean_defect=abs(err['relative_rms']**2-pe**2-gap**2)/max(err['relative_rms']**2,1e-300),residual_rms=rms(R[:,j])/den)
        audit=Path('stage7_results/audit100')/f'F5_d{P.d}_equicorrelation_{seed}.npz'
        if P.case=='F5' and audit.exists():
            with np.load(audit) as f:
                if np.array_equal(f['x'],xv):
                    ja=np.searchsorted(TALL,f['t']);err.update(fine_audit_rms=rms(pred[:,ja]-f['Y'])/rms(f['Y']),fine_reference_uncertainty=rms(f['U'])/rms(f['Y']))
        near=np.flatnonzero((TALL>0)&(TALL<=.01));dd,gg=shapep[m]
        row.update(err,**metrics(P,xv,TALL,pred),**shape_metrics(P,xv,TALL,ia,dd,gg),reference_kind=kind,
            near_absolute_rms=rms(pred[:,near]-Y[:,near]),maturity_absolute_rms=rms(pred[:,0]-Y[:,0]),audit_assets=json.dumps(ia))
        row['status']='shape_slack_present' if m!='price_dense' and row.get('shape_infeasible_slabs',0)>0 else 'ok'
        rows.append(row);preds[m]=pred
        print(P.case,P.d,seed,m,'price',row['relative_rms'],'near',row['near_rms'],'negative',row['negative_fraction'],'delta−',row['delta_lower_fraction'],'convex−',row['convex_fraction'],flush=True)
        if Yq is not None:strows.append(dict(case=P.case,d=P.d,seed=seed,method=m,**evaluate(Yq,Uq,stressp[m])))
        for (tag,i),(gr,gu) in greekrefs.items():
            gp=greekp[tag,m,i]
            for k,t in enumerate(GT):
                den=np.sqrt(np.mean(gr[:,k]**2,axis=0));ab=np.sqrt(np.mean((gr[:,k]-gp[:,k])**2,axis=0));un=np.sqrt(np.mean(gu[:,k]**2,axis=0))
                rel=ab/np.maximum(den,1e-300);ur=un/np.maximum(den,1e-300)
                grows.append(dict(case=P.case,d=P.d,seed=seed,method=m,grid=tag,asset=i,tau=t,delta_relative_rms=rel[0],gamma_relative_rms=rel[1],delta_absolute_rms=ab[0],gamma_absolute_rms=ab[1],
                    delta_reference_rms=den[0],gamma_reference_rms=den[1],delta_reference_uncertainty=ur[0],gamma_reference_uncertainty=ur[1]))
    stem=f'{P.case}_d{P.d}_{seed}';np.savez_compressed(args.output/f'{stem}.npz',x=xv,t=TALL,Y=Y,U=U,ell=eV,**preds)
    np.savez_compressed(args.output/f'shape_{stem}.npz',x=xv,t=TALL,assets=np.asarray(ia),**{f'{m}_delta':z[0] for m,z in shapep.items()},**{f'{m}_gamma':z[1] for m,z in shapep.items()})
    # Save trained coefficients for repeatable inference and additional audits, not price labels.
    np.savez_compressed(args.output/f'coeff_{stem}.npz',assets=np.asarray(ix),t=TALL,**{f'{r["method"]}_C':cc for r,_,_,_,cc,_,_ in entries},**{f'{r["method"]}_Z':zz for r,_,_,_,_,_,zz in entries})
    if trajectories:np.savez_compressed(args.output/f'trajectory_{stem}.npz',**trajectories)
    if Yq is not None:np.savez_compressed(args.output/f'stress_{stem}.npz',x=xq,t=TALL,Y=Yq,U=Uq,**stressp)
    for tag,xx in [('frozen',xg),('stress',xq)]:
        if xx is not None:
            np.savez_compressed(args.output/f'greeks_{tag}_{stem}.npz',x=xx,t=GT,**{f'Y_a{i}':v[0] for (g,i),v in greekrefs.items() if tag==g},
              **{f'U_a{i}':v[1] for (g,i),v in greekrefs.items() if tag==g},**{f'{m}_a{i}':v for (g,m,i),v in greekp.items() if tag==g})
    return rows,grows,strows,slablogs,fdrows,source_audit

def main():
    p=argparse.ArgumentParser();p.add_argument('--cases',nargs='+',default=['F5']);p.add_argument('--dim',type=int,default=8);p.add_argument('--seeds',type=int,nargs='+',default=[42,142,242])
    p.add_argument('--points',type=int,default=4096);p.add_argument('--validation',type=int,default=256);p.add_argument('--price-guards',type=int,default=512);p.add_argument('--shape-guards',type=int,default=64)
    p.add_argument('--greek-points',type=int,default=64);p.add_argument('--stress-points',type=int,default=32)
    p.add_argument('--step',type=float,default=2e-4);p.add_argument('--max-order',type=int,default=40);p.add_argument('--source-order',type=int,default=6)
    p.add_argument('--tol',type=float,default=1e-7);p.add_argument('--rounds',type=int,default=6);p.add_argument('--per-group',type=int,default=12);p.add_argument('--local-budget',type=float,default=.25);p.add_argument('--relaxed-budget',type=float,default=1.0);p.add_argument('--global-budget',type=float,default=.10)
    p.add_argument('--sampling',choices=['uniform','interface','transport'],default='uniform');p.add_argument('--output',type=Path,default=Path('stage11_results/main'));a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True);(a.output/'settings.json').write_text(json.dumps(vars(a),default=str,indent=2));allrows=[[] for _ in range(6)]
    for c in a.cases:
        for seed in a.seeds:
            r=study(Model(c,1 if c=='F1' else a.dim),seed,a)
            for l,q,name in zip(allrows,r,['records','greeks','stress','slabs','fd_audit','source_interpolation']):l.extend(q);write_csv(a.output/(name+'.csv'),l)
if __name__=='__main__':main()
