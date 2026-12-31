"""Exploratory exact-constant, fixed-gate and transported Petrov test ablations.
All parent price predictions already frozen; no reference labels used in
constructing variants. Equal rank and test-row ceilings."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,time
from pathlib import Path
import numpy as np
from scipy import linalg as la
from models import Model,states,TIMES
from run_stage13 import grids,interface,make_lift,lift_values,project_metrics,calibration
from run_stage14 import source_full
from verify_results11 import raw
from graph13 import graph,diagnostic
from sampling5 import sample
from stress9 import stress_states
from recover13 import Recovery13
from recover12 import BASE,AUDIT
from stabilize14 import Stabilizer14
from bounds9 import bounds,metrics
from estimator12 import TransportMixture,time_grid,estimate
from audit_trajectory10 import eval_trajectory
from run_stage6 import TALL,rms,timed,write_csv
from verify_results13 import read

def explicit_constant(V,L,C,nassets):
    """Keep r columns, replace ill-conditioned implicit constant by the
    actual raw unit coordinate. Complement in training graph. Do not claim
    equality of numerical spans if original implicit constant is inaccurate."""
    r=C.shape[1];e=np.zeros(C.shape[0]);e[len(e)-2*nassets-1]=1
    A=graph(V,L);ae=A@e;assert_all=np.linalg.norm(ae);e=e/assert_all;ae=A@e
    Z=la.null_space((ae@(A@C))[None,:],rcond=1e-12)
    if Z.shape[1]!=r-1:raise ValueError("constant restriction rank mismatch")
    Q=C@Z;Q-=np.outer(e,ae@(A@Q))
    _,s,vt=la.svd(A@Q,full_matrices=False)
    if s[-1]<s[0]*1e-12:raise ValueError("constant-complement rank loss")
    Q=Q@(vt.T/s[None,:])
    W=np.column_stack((Q,e))
    assert W.shape==C.shape
    return W

def follow(path,out):
    start=time.perf_counter();stem=path.name.removesuffix('_fit.npz');case,d,seed=stem.split('_');P=Model(case,int(d[1:]));seed=int(seed)
    f=np.load(path);ix=f['assets'].tolist();mesh=f['mesh'];parent=read(path.with_name(stem+'_records.csv'));xx=grids(P,seed)
    rawx={k:raw(P,f[k+'_x'],ix) for k in ['uniform','fixed','adaptive']}
    vp={k:raw(P,x,ix) for k,x in xx.items()};ell={k:lift_values(P,x,TALL) for k,x in xx.items()};rl={k:make_lift(P,x).fields(TALL)[1] for k,x in xx.items()}
    cal=[raw(P,x,ix) for x in calibration(P,seed)]
    xp=interface(P,128,seed+1370000);(vg,lg),gb=timed(raw,P,xp,ix)
    tc=(mesh[:-1,None]+np.diff(mesh)[:,None]*BASE).ravel();ta=(mesh[:-1,None]+np.diff(mesh)[:,None]*AUDIT).ravel();tg=np.r_[tc,ta]
    gv,gt=timed(lift_values,P,xp,tg);gap=bounds(P,xp,tg)[0]-gv
    bc=gap[:,:len(tc)].reshape(128,60,len(BASE)).transpose(1,0,2);ba=gap[:,len(tc):].reshape(128,60,len(AUDIT)).transpose(1,0,2)
    qt,qw=time_grid(mesh,TIMES[1:],3);audit=[]
    for i in range(2):
        mix=TransportMixture(P,64,seed+1390000+10001*i);v,l=raw(P,mix.x,ix);R=make_lift(P,mix.x).fields(qt)[1];audit.append((mix,v,l,R))
    nr=make_lift(P,xx['narrow']).fields(qt)[1]
    # Actual new transported state law (same design as Stage13 follow-up,
    # but fixed adaptive basis from parent).
    Xtr=np.vstack((states(P.d,1024,seed+1300000)[:512],interface(P,128,seed+1310000),stress_states(P,128,seed+1320000),sample(P,256,seed+1335000,'transport')[0]))
    (vt,lt),transcost=timed(raw,P,Xtr,ix);gtrow=np.r_[np.zeros(512,int),np.ones(128,int),np.full(128,2),np.full(256,3)]
    cu,cs=timed(explicit_constant,*rawx['uniform'],f['uniform_C'],len(ix))
    ca,as_=timed(explicit_constant,*rawx['adaptive'],f['adaptive_C'],len(ix))
    trials={
      'fixed':(f['fixed_C'],f['fixed_x'],*rawx['fixed'],f['fixed_groups'],'fixed_free',0.,['gate','gate_budget']),
      'exact_petrov':(cu,f['fixed_x'],*rawx['fixed'],f['fixed_groups'],'petrov_free',cs,['free','gate']),
      'exact_adaptive':(ca,f['adaptive_x'],*rawx['adaptive'],f['adaptive_groups'],'adaptive_free',as_,['free','gate']),
      'transport_test':(f['adaptive_C'],Xtr,vt,lt,gtrow,'adaptive_free',transcost,['free','gate','gate_budget'])
    }
    fit={'mesh':mesh,'assets':ix};rows=[];logs=[];est=[];point=[];graphrows=[];const=[];pred={law:{} for law in xx};Rval={};phis={};sources={}
    for k,(C,x,V,L,g,parent_m,extra,modes) in trials.items():
        # Parent includes all construction and recovery; conservative follow-up
        # standalone cost charges full parent, new test-bank work and new solve.
        base=float(next(r['offline_seconds'] for r in parent if r['method']==parent_m))
        ftime=time.perf_counter();sol=Recovery13(V@C,L@C,mesh,g);fs=time.perf_counter()-ftime
        key='fixed' if k in ('fixed','exact_petrov') else 'adaptive' if k=='exact_adaptive' else 'transport'
        if key not in sources:
            (full,_,_),ts=timed(source_full,P,x,seed,sol);sources[key]=(full,ts)
        full,ts=sources[key];pr,ps=timed(lambda:np.array([sol.Q.T@(sol.sw[:,None]*v) for v in full]))
        st,sg=timed(Stabilizer14,sol);di0=st.diagnostics(False);di1=st.diagnostics(True)
        fit[k+'_C']=C;fit[k+'_x']=x;fit[k+'_groups']=g
        if k.startswith('exact_'):repair=np.zeros(C.shape[1]);repair[-1]=1/C[len(C)-2*len(ix)-1,-1]
        else:repair=f[('adaptive' if k=='transport_test' else 'fixed')+'_repair']
        fit[k+'_repair']=repair
        # Report constant value/operator defect before/after on all laws.
        for law,(v,l) in [('test',(V,L)),*vp.items()]:
            const.append(dict(design=k,law=law,value_defect=float(np.max(abs(v@C@repair-1))),operator_defect=float(np.max(abs(l@C@repair-P.r)))))
        for law,(v,l) in vp.items():phis[law,k]=v@C
        probes=[(z,*v) for z,v in zip(('cal_transport','cal_interface','cal_narrow'),cal)]+[(z,*v) for z,v in vp.items()]
        graphrows.extend(dict(design=k,**z) for z in diagnostic(V,L,C,probes))
        for mode in modes:
            m=k+'_'+mode;(tr,co,sl),rec=timed(st.solve,full,pr,vg@C,bc,ba,mode)
            fit[m+'_trace']=tr;fit[m+'_coefficients']=co;logs.extend(dict(method=m,**z) for z in sl)
            z,dz=eval_trajectory(mesh,tr,co,TALL);zt,dzt=eval_trajectory(mesh,tr,co,qt)
            for law,(v,l) in vp.items():
                pred[law][m]=ell[law]+phis[law,k]@z;Rval[law,m]=phis[law,k]@dz+(l@C)@z+rl[law]
            for i,(mix,v,l,Rl) in enumerate(audit):
                R=(v@C)@dzt+(l@C)@zt+Rl
                est.extend(dict(method=m,rep=i,**q) for q in estimate(P,mix,qt,qw,R,TIMES[1:]))
                point.append(dict(method=m,law=f'transport_rep{i}',space_time_rms=float(np.sqrt(np.mean(R*R@qw))),max_abs_residual=float(np.max(abs(R)))))
            v,l=vp['narrow'];R=(v@C)@dzt+(l@C)@zt+nr
            point.append(dict(method=m,law='narrow',space_time_rms=float(np.sqrt(np.mean(R*R@qw))),max_abs_residual=float(np.max(abs(R)))))
            # Measure complete fixed-grid online evaluation afresh.
            _,on=timed(lambda:lift_values(P,xx['fixed'],TALL)+(raw(P,xx['fixed'],ix)[0]@C)@z)
            off=base+extra+fs+ts+ps+rec+(sg if mode!='free' else 0)+(gb+gt if mode=='gate_budget' else 0)
            diag=di0 if mode=='free' else di1
            row=dict(method=m,design=k,mode=mode,parent_method=parent_m,rank=C.shape[1],rank_cap=37+2*len(ix),training_points=len(x),offline_seconds=off,online_seconds=on,total_seconds=off+on,parent_seconds=base,new_bank_or_basis_seconds=extra,
              max_endpoint_repair_defect=max(q['guard_endpoint_defect'] for q in sl),guard_max=max(q['guard_max'] for q in sl),audit_max=max(q['audit_max'] for q in sl),**diag)
            if mode=='gate_budget':row.update(mean_alpha=float(np.mean([q['alpha'] for q in sl])),max_budget_ratio=max(q[f'accepted_law{i}']/max(q[f'free_law{i}'],1e-300) for q in sl for i in np.unique(g)))
            rows.append(row)
    np.savez_compressed(out/(stem+'_fit.npz'),**fit)
    np.savez_compressed(out/(stem+'_pred.npz'),t=TALL,**{f'x_{l}':x for l,x in xx.items()},**{f'{l}__{m}':p for l in xx for m,p in pred[l].items()})
    # Use parent independent reference only AFTER all follow-up fits frozen.
    ref=np.load(path.with_name(stem+'_reference.npz'))
    for r in rows:
        m=r['method'];k=r['design']
        for law,x in xx.items():
            q=project_metrics(ref[law+'_Y'],ref[law+'_U'],pred[law][m],ell[law],phis[law,k],Rval[law,m]);q.update(metrics(P,x,TALL,pred[law][m]))
            r.update({z if law=='fixed' else 'narrow_'+z:v for z,v in q.items()})
    for q in est:
        j=np.searchsorted(TALL,q['tau']);e=rms(pred['fixed'][q['method']][:,j]-ref['fixed_Y'][:,j]);q.update(actual_rms=e,effectivity=q['transport_bound']/max(e,1e-300))
    for k,rr in [('records',rows),('slabs',logs),('transport',est),('pointwise',point),('graph',graphrows),('constant',const)]:
        write_csv(out/(stem+'_'+k+'.csv'),[dict(case=case,d=P.d,seed=seed,**q) for q in rr])
    print(stem,'followup',round(time.perf_counter()-start,1),[(r['method'],round(r['relative_rms'],7)) for r in rows],flush=True)
def main():
    a=argparse.ArgumentParser();a.add_argument('--root',type=Path,default=Path('stage14_results/main'));a.add_argument('--out',type=Path,default=Path('stage14_results/followup'));a.add_argument('--only',nargs='+',default=['F5_d50','F5_d100']);a.add_argument('--resume',action='store_true');p=a.parse_args();p.out.mkdir(parents=True,exist_ok=True)
    for path in sorted(p.root.glob('*_fit.npz')):
        if not any(i in path.name for i in p.only) or not path.with_name(path.name.replace('_fit.npz','_records.csv')).exists():continue
        if p.resume and (p.out/path.name.replace('_fit.npz','_records.csv')).exists():continue
        follow(path,p.out)
if __name__=='__main__':main()
