"""Fresh equal-rank Stage14 endpoint-gated and Petrov recovery trials."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,time
from pathlib import Path
import numpy as np
from models import Model,states,TIMES
from run_stage13 import calibration,interface,grids,make_lift,lift_values,ref_grid,project_metrics
from run_stage11 import aset
from verify_results11 import raw
from graph13 import basis,diagnostic
from design14 import design14
from recover13 import Recovery13
from stabilize14 import Stabilizer14
from recover12 import BASE,AUDIT
from recovery8 import mesh8
from source12 import CachedSource12,plan_edges
from estimator12 import TransportMixture,estimate,time_grid
from audit_trajectory10 import eval_trajectory
from bounds9 import bounds,metrics
from run_stage6 import TALL,timed,rms,write_csv,evaluate
from collective7 import conditional_collective
from max8 import maximum_local_quadrature
from references import geometric_call
MODES={'uniform':['free','gate','hom_gate'],'petrov':['free','gate'],'fixed':['free'],'adaptive':['free','gate','gate_budget']}

def source_full(P,x,seed,sol):
    if P.case=='F4':
        edges,plan=plan_edges(make_lift(P,interface(P,32,seed+1400000)),5)
        lift=make_lift(P,x);ff=CachedSource12(lift,edges,5)
        # Disjoint log-time points for source approximation check.
        tt=10.**np.linspace(-5.9,-.01,19)
        e,rel,n=ff.audit(tt)
        audit=dict(source_abs_rms_max=float(np.max(e)),source_rel_rms_max=float(np.max(rel)),source_points=ff.npoints)
    else:
        lift=make_lift(P,x);ff=lambda t:-lift.fields(t)[1];audit=dict(source_abs_rms_max=0.,source_rel_rms_max=0.,source_points=0);plan=[]
    full=np.array([ff(l+sol.q*(h-l)) for l,h in zip(sol.mesh[:-1],sol.mesh[1:])])
    return full,audit,plan

def study(P,seed,out):
    t0=time.perf_counter();stem=f'{P.case}_d{P.d}_{seed}';mesh=mesh8('dyadic');nsl=len(mesh)-1;ix=aset(P)
    designs,ib,inn,selection,sel,petcost=design14(P,seed,ix)
    xs=states(P.d,128,seed+1330000);(Vs,Ls),ss=timed(raw,P,xs,ix)
    # Known-price-free calibration used only in preflight replay, not fits.
    cal=[];calcost=0
    for x in calibration(P,seed):
        (v,l),s=timed(raw,P,x,ix);cal.append((v,l));calcost+=s
    xp=interface(P,128,seed+1370000);(Vp,Lp),gbs=timed(raw,P,xp,ix)
    tc=(mesh[:-1,None]+np.diff(mesh)[:,None]*BASE).ravel();ta=(mesh[:-1,None]+np.diff(mesh)[:,None]*AUDIT).ravel();tg=np.r_[tc,ta]
    gval,gts=timed(lift_values,P,xp,tg)
    gap=bounds(P,xp,tg)[0]-gval
    bc=gap[:,:len(tc)].reshape(len(xp),nsl,len(BASE)).transpose(1,0,2);ba=gap[:,len(tc):].reshape(len(xp),nsl,len(AUDIT)).transpose(1,0,2)
    xx=grids(P,seed);vb={};lb={};ell={};rl={};online={}
    for law,x in xx.items():
        (vb[law],lb[law]),s=timed(raw,P,x,ix)
        ell[law],e=timed(lift_values,P,x,TALL);rl[law]=make_lift(P,x).fields(TALL)[1];online[law]=s+e
    qt,qw=time_grid(mesh,TIMES[1:],3);aud=[]
    for rep in range(2):
        mix=TransportMixture(P,64,seed+1390000+10001*rep)
        v,l=raw(P,mix.x,ix);rr=make_lift(P,mix.x).fields(qt)[1];aud.append((mix,v,l,rr))
    nr=make_lift(P,xx['narrow']).fields(qt)[1]
    rows=[];slabs=[];stability=[];attempts=[];graphrows=[];actrows=[];srcrows=[];estrows=[];pts=[];srcaudit=[]
    fit={'mesh':mesh,'assets':ix,'adaptive_b':ib,'adaptive_n':inn};bases={};source={};pred={law:{} for law in xx};rval={};phi={}
    for name,modes in MODES.items():
        bname='uniform' if name=='petrov' else 'adaptive' if name=='transport' else name
        tname='fixed' if name=='petrov' else name
        x,V,L,groups,cost=designs[tname]
        if name=='petrov':cost=petcost
        if bname not in bases:
            xb,vb0,lb0,_,_=designs[bname]
            (C,repair,_,acts,srcs),bs=timed(basis,P,xb,vb0,lb0,xs,Vs,Ls,lambda z:make_lift(P,z,True),len(ix))
            bases[bname]=(C,repair,bs)
            actrows.extend(dict(design=bname,**z) for z in acts);srcrows.extend(dict(design=bname,**z) for z in srcs)
        C,repair,bs=bases[bname]
        fit[name+'_C']=C;fit[name+'_repair']=repair;fit[name+'_x']=x;fit[name+'_groups']=groups
        v=V@C;l=L@C
        sol,fs=timed(Recovery13,v,l,mesh,groups)
        if tname not in source:
            (full,audit,plan),ssource=timed(source_full,P,x,seed,sol)
            source[tname]=(full,ssource)
            srcaudit.append(dict(test_design=tname,**audit))
        full,ssource=source[tname];proj,ps=timed(lambda:np.array([sol.Q.T@(sol.sw[:,None]*f) for f in full]))
        stab,gs=timed(Stabilizer14,sol)
        for q in stab.attempts:attempts.append(dict(design=name,**q))
        diag0=stab.diagnostics(False);diagg=stab.diagnostics(True)
        probes=[(k,v0,l0) for k,(v0,l0) in zip(('cal_transport','cal_interface','cal_narrow'),cal)]
        probes += [(k,vb[k],lb[k]) for k in xx]+[(f'transport_rep{i}',v0,l0) for i,(_,v0,l0,_) in enumerate(aud)]
        graphrows.extend(dict(design=name,**q) for q in diagnostic(V,L,C,probes))
        # Charge the finite calibration graph evaluation only in explicit
        # policy scoring; all actual fits and gates are label/calibration-free.
        for law in xx:phi[law,name]=vb[law]@C
        guard=Vp@C
        for mode in modes:
            m=name+'_'+mode
            if mode=='free':
                # Actual inherited baseline timing: diagnostic residual arrays
                # are additional validation work, not baseline recovery cost.
                (tr,co,_),rec=timed(sol.solve,proj,guard,bc,ba,repair,False)
                tr0,co0,logs=stab.solve(full,proj,guard,bc,ba,'free')
                np.testing.assert_allclose(tr,tr0,rtol=3e-10,atol=1e-10)
                np.testing.assert_allclose(co,co0,rtol=3e-10,atol=1e-10)
                dg=diag0
            else:
                (tr,co,logs),rec=timed(stab.solve,full,proj,guard,bc,ba,mode);dg=diagg
            fit[m+'_trace']=tr;fit[m+'_coefficients']=co
            st=dict(method=m,design=name,**dg)
            stability.append(st);slabs.extend(dict(method=m,**q) for q in logs)
            z,dz=eval_trajectory(mesh,tr,co,TALL);zt,dzt=eval_trajectory(mesh,tr,co,qt)
            for law in xx:
                pred[law][m]=ell[law]+phi[law,name]@z
                rval[law,m]=phi[law,name]@dz+(lb[law]@C)@z+rl[law]
            _,on=timed(lambda:ell['fixed']+(vb['fixed']@C)@z)
            narrow=(vb['narrow']@C)@dzt+(lb['narrow']@C)@zt+nr
            for law,R in [('narrow',narrow)]:
                pts.append(dict(method=m,law=law,max_abs_residual=float(np.max(abs(R))),space_time_rms=float(np.sqrt(np.mean(R*R@qw)))))
            for i,(mix,v0,l0,Rl) in enumerate(aud):
                R=(v0@C)@dzt+(l0@C)@zt+Rl
                pts.append(dict(method=m,law=f'transport_rep{i}',max_abs_residual=float(np.max(abs(R))),space_time_rms=float(np.sqrt(np.mean(R*R@qw)))))
                estrows.extend(dict(method=m,rep=i,**q) for q in estimate(P,mix,qt,qw,R,TIMES[1:]))
            off=cost+ss+bs+ssource+fs+ps+rec+(gs if mode!='free' else 0.)+(gbs+gts if mode=='gate_budget' else 0.)
            row=dict(method=m,design=name,basis_design=bname,test_design=tname,mode=mode,rank=C.shape[1],rank_cap=37+2*len(ix),training_points=1024,
                candidate_rows=2048 if name=='transport' else 1792 if name=='adaptive' else 1536 if name=='petrov' else 1024,
                design_seconds=cost,basis_seconds=bs,source_seconds=ssource+ps,factor_seconds=fs,recovery_seconds=rec,gate_seconds=gs if mode!='free' else 0.,
                policy_diagnostic_seconds=gs+calcost,offline_seconds=off,online_seconds=online['fixed']+on,total_seconds=off+online['fixed']+on,
                guard_max=max(q['guard_max'] for q in logs),audit_max=max(q['audit_max'] for q in logs),endpoint_guard_max=max(q['endpoint_guard_max'] for q in logs),
                max_endpoint_repair_defect=max(q['guard_endpoint_defect'] for q in logs),
                integrated_training_residual=float(np.sqrt(np.diff(mesh)@np.array([q['accepted_residual']**2 for q in logs]))),
                **dg)
            if mode=='gate_budget':
                row.update(mean_alpha=float(np.mean([q['alpha'] for q in logs])),max_budget_ratio=max(q[f'accepted_law{i}']/max(q[f'free_law{i}'],1e-300) for q in logs for i in np.unique(groups)))
            rows.append(row)
        print(stem,name,'rank',C.shape[1],'interval_log',round(diag0['interval_log10'],3),'->',round(diagg['interval_log10'],3),'cap',stab.cap,'seconds',round(time.perf_counter()-t0,1),flush=True)
    direct=[];x=xx['fixed']
    def add(m,fun,**meta):
        p,s=timed(fun);pred['fixed'][m]=p
        direct.append(dict(method=m,offline_seconds=0.,online_seconds=s,total_seconds=s,**meta))
    add('lift_only',lambda:lift_values(P,x,TALL))
    if P.case=='F4':
        for nz,ny in [(4,24),(8,40),(16,64),(24,96)]:
            add(f'direct_{nz}x{ny}',lambda:np.column_stack([maximum_local_quadrature(P,x,t,nz,ny) for t in TALL]),factor_order=nz,threshold_order=ny)
    elif P.case in ('F3','F5'):
        for power in (10,12,14):
            add(f'direct_rqmc_{power}x4',lambda:np.column_stack([conditional_collective(P,x,t,2**power,4,seed+1410000)[0] for t in TALL]),paths=2**power,reps=4)
    else:add('analytic',lambda:np.column_stack([geometric_call(P,x,t) for t in TALL]))
    np.savez_compressed(out/(stem+'_fit.npz'),**fit)
    np.savez_compressed(out/(stem+'_pred.npz'),t=TALL,x_fixed=xx['fixed'],x_narrow=xx['narrow'],**{f'{law}__{m}':p for law in xx for m,p in pred[law].items()})
    print(stem,'predictions frozen, starting independent references',flush=True)
    ref={};power=16 if P.d>=100 else 15
    for law,x in xx.items():
        (Y,U),rt=timed(ref_grid,P,x,seed+1420000,power);ref[law]=(Y,U,rt)
    for r in rows:
        for law in xx:
            pr=project_metrics(*ref[law][:2],pred[law][r['method']],ell[law],phi[law,r['design']],rval[law,r['method']])
            pr.update(metrics(P,xx[law],TALL,pred[law][r['method']]))
            r.update({k if law=='fixed' else 'narrow_'+k:v for k,v in pr.items()})
    for r in direct:r.update(evaluate(*ref['fixed'][:2],pred['fixed'][r['method']]))
    for r in estrows:
        j=np.searchsorted(TALL,r['tau']);e=rms(pred['fixed'][r['method']][:,j]-ref['fixed'][0][:,j]);r.update(actual_rms=e,effectivity=r['transport_bound']/max(e,1e-300))
    np.savez_compressed(out/(stem+'_reference.npz'),t=TALL,**{f'{law}_{attr}':ref[law][i] for law in xx for i,attr in enumerate(('Y','U'))})
    for k,data in [('records',rows),('direct',direct),('slabs',slabs),('stability',stability),('attempts',attempts),('graph',graphrows),('transport',estrows),('pointwise',pts),('selection',selection),('actions',actrows),('source_actions',srcrows),('source_audit',srcaudit)]:
        write_csv(out/(stem+'_'+k+'.csv'),[dict(case=P.case,d=P.d,seed=seed,**q) for q in data])
    print(stem,'DONE',round(time.perf_counter()-t0,1),[(r['method'],float(f"{r['relative_rms']:.5g}")) for r in rows],flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--cases',nargs='+',default=['F4:8','F5:8','F5:50','F5:100']);p.add_argument('--seeds',type=int,nargs='+',default=[644,744,844]);p.add_argument('--output',type=Path,default=Path('stage14_results/main'));p.add_argument('--resume',action='store_true');a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    for case_d in a.cases:
        case,d=case_d.split(':')
        for seed in a.seeds:
            P=Model(case,int(d))
            if a.resume and (a.output/f'{P.case}_d{P.d}_{seed}_records.csv').exists():continue
            study(P,seed,a.output)
if __name__=='__main__':main()
