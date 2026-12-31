"""Stage 13 matched design, graph screening, continuity-preserving local
multi-law residual budgets, independently scrambled price and residual audits."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,json,time
from pathlib import Path
import numpy as np
from scipy import linalg as la
from models import Model,states,TIMES
from verify_results11 import raw
from run_stage11 import aset
from sampling5 import sample
from stress9 import stress_states
from graph13 import doptimal,basis,diagnostic
from proxy12 import PartialMaxLift
from lift8 import LocalLift
from source12 import plan_edges,CachedSource12
from recover13 import Recovery13
from recover12 import BASE,AUDIT
from recovery8 import mesh8
from audit_trajectory10 import eval_trajectory
from estimator12 import TransportMixture,estimate,time_grid
from bounds9 import bounds,metrics
from run_stage6 import evaluate,TALL,rms,write_csv,timed
from max8 import maximum_local_quadrature
from collective7 import conditional_collective
from references import geometric_call

def make_lift(P,x,action=False):
    return PartialMaxLift(P,x,0 if action else .75,4,40,True) if P.case=='F4' else LocalLift(P,x)
def lift_values(P,x,t):
    l=make_lift(P,x);return l.values(t) if P.case=='F4' else l.fields(t)[0]
def interface(P,n,seed):return sample(P,n,seed,'interface-tie' if P.case=='F4' else 'interface')[0]
def grids(P,seed):
    n=128 if P.d<=8 else 64
    return dict(fixed=states(P.d,n,seed+1350000),narrow=stress_states(P,n,seed+1360000))
def calibration(P,seed):
    return [sample(P,128,seed+1340000,'transport')[0],interface(P,128,seed+1341000),stress_states(P,128,seed+1342000)]
def design(P,seed,ix):
    """Budget accounting: each bank block evaluated once; standalone
    costs charge every block that a particular design requires."""
    blocks={};cost={};xy={}
    def add(name,x):
        xy[name]=x;blocks[name],cost[name]=timed(raw,P,x,ix)
    add('uniform',states(P.d,1024,seed+1300000))
    # Sharing first 512 of uniform would not be the same Sobol design
    # when independent candidate blocks are needed; use actual prefix.
    add('base',xy['uniform'][:512])
    add('b0',interface(P,128,seed+1310000));add('n0',stress_states(P,128,seed+1320000))
    for tag,fun,offset in [('b',interface,1311000),('n',stress_states,1321000)]:
        for i,n in enumerate((128,256,128)):add(tag+str(i+1),fun(P,n,seed+offset+100*i))
    def stack(names):
        return np.vstack([xy[k] for k in names]),np.vstack([blocks[k][0] for k in names]),np.vstack([blocks[k][1] for k in names])
    X0,V0,L0=stack(['base','b0','n0'])
    Xb,Vb,Lb=stack(['b1','b2','b3']);Xn,Vn,Ln=stack(['n1','n2','n3'])
    (choice,logs),sel=timed(doptimal,V0,L0,[(Vb,Lb),(Vn,Ln)])
    (ib,inn)=choice
    Xf,Vf,Lf=np.vstack((X0,Xb[:128],Xn[:128])),np.vstack((V0,Vb[:128],Vn[:128])),np.vstack((L0,Lb[:128],Ln[:128]))
    Xa,Va,La=np.vstack((X0,Xb[ib],Xn[inn])),np.vstack((V0,Vb[ib],Vn[inn])),np.vstack((L0,Lb[ib],Ln[inn]))
    g=np.r_[np.zeros(512,int),np.ones(128,int),np.full(128,2),np.ones(128,int),np.full(128,2)]
    fixedcost=sum(cost[k] for k in ('base','b0','n0','b1','n1'))
    adaptcost=sum(cost[k] for k in cost if k!='uniform')+sel
    full={'uniform':(xy['uniform'],*blocks['uniform'],np.zeros(1024,int),cost['uniform']),
      'fixed':(Xf,Vf,Lf,g,fixedcost),'adaptive':(Xa,Va,La,g,adaptcost)}
    return full,ib,inn,logs,sel

def ref_grid(P,x,seed,power,reps=8):
    if P.case in ('F1','F2'):
        yy=np.column_stack([geometric_call(P,x,t) for t in TALL]);return yy,np.zeros_like(yy)
    if P.case=='F4':
        yy=np.column_stack([maximum_local_quadrature(P,x,t,32,96) for t in TALL])
        y0=np.column_stack([maximum_local_quadrature(P,x,t,24,96) for t in TALL]);return yy,abs(yy-y0)
    y,u=zip(*(conditional_collective(P,x,t,2**power,reps,seed) for t in TALL))
    return np.column_stack(y),np.column_stack(u)

def project_metrics(Y,U,p,ell,phi,R):
    i=np.searchsorted(TALL,TIMES[1:]);den=max(rms(Y[:,i]),1e-300)
    q,s,_=la.svd(phi,full_matrices=False);q=q[:,s>s[0]*1e-11]
    z=q@(q.T@(Y[:,i]-ell[:,i]))
    pr=rms(z+ell[:,i]-Y[:,i])/den;gp=rms(p[:,i]-ell[:,i]-z)/den;err=evaluate(Y,U,p)
    return dict(**err,projection_rms=pr,recovery_gap=gp,projection_rank=q.shape[1],pythagorean_defect=abs(err['relative_rms']**2-pr**2-gp**2),residual_rms=rms(R[:,i])/den)

def study(P,seed,out,regression=False):
    start=time.perf_counter();ix=aset(P);mesh=mesh8('dyadic');nsl=len(mesh)-1
    modes={'uniform':['free'],'fixed':['free','lower','budget'],'adaptive':['free'],'screened':['free','lower','budget']}
    sample_design,ib,inn,selection,sel=design(P,seed,ix)
    xs=states(P.d,128,seed+1330000);(Vs,Ls),st=timed(raw,P,xs,ix)
    calx=calibration(P,seed);cal=[];calcost=0.
    for xx in calx:
        (v,l),s=timed(raw,P,xx,ix);cal.append((v,l));calcost+=s
    xp=interface(P,128,seed+1370000);(Vp,Lp),gbs=timed(raw,P,xp,ix)
    tc=(mesh[:-1,None]+np.diff(mesh)[:,None]*BASE).ravel();ta=(mesh[:-1,None]+np.diff(mesh)[:,None]*AUDIT).ravel();tg=np.r_[tc,ta]
    (gval),gts=timed(lift_values,P,xp,tg);gap=bounds(P,xp,tg)[0]-gval
    bc=gap[:,:len(tc)].reshape(len(xp),nsl,len(BASE)).transpose(1,0,2)
    ba=gap[:,len(tc):].reshape(len(xp),nsl,len(AUDIT)).transpose(1,0,2)
    xx=grids(P,seed);vb={};lb={};ell={};rl={};online={}
    for law,x in xx.items():
        (vb[law],lb[law]),vsec=timed(raw,P,x,ix)
        # Main inference charges actual value-only lift, plus bank time
        # (raw evaluator computes operator columns too).
        ell[law],es=timed(lift_values,P,x,TALL)
        rl[law]=make_lift(P,x).fields(TALL)[1]
        online[law]=vsec+es
    audit=[]
    # Two independent scrambles; 256 states per mixture.
    qt,qw=time_grid(mesh,TIMES[1:],3)
    for rep in range(2):
        mix=TransportMixture(P,64,seed+1390000+rep*10001);v,l=raw(P,mix.x,ix);R=make_lift(P,mix.x).fields(qt)[1]
        audit.append((mix,v,l,R))
    nR=make_lift(P,xx['narrow']).fields(qt)[1]
    rows=[];graphrows=[];screenrows=[];slabrows=[];estrows=[];pointrows=[];actrows=[];srcrows=[];source_rows=[]
    fit={};pred={law:{} for law in xx};Rval={};phi={};tsource={}
    for name,ml in modes.items():
        key='adaptive' if name=='screened' else name
        x,V,L,groups,bankcost=sample_design[key]
        if key not in tsource:
            srcstart=time.perf_counter();lift=make_lift(P,x);solq=Recovery13 # placeholder for type only
            if P.case=='F4':
                edges,plan=plan_edges(make_lift(P,interface(P,32,seed+1400000)),5)
                for r in plan:source_rows.append(dict(design=key,**r))
                cache=CachedSource12(lift,edges,5)
                Ffun=cache
            else:Ffun=lambda t,lift=lift:-lift.fields(t)[1]
            elapsed=time.perf_counter()-srcstart
            tsource[key]=(Ffun,elapsed)
        Ffun,source_cost=tsource[key]
        (C,repair,slogs,aa,ss),basis_sec=timed(basis,P,x,V,L,xs,Vs,Ls,lambda y:make_lift(P,y,True),len(ix),cal if name=='screened' else None)
        for r in slogs:
            screenrows.append(dict(design=name,**{k:json.dumps(v) if isinstance(v,list) else v for k,v in r.items()}))
        actrows.extend(dict(design=name,**r) for r in aa);srcrows.extend(dict(design=name,**r) for r in ss)
        # Probe calibrators and independent laws. They never enter legacy basis.
        probes=[(k,v,l) for k,(v,l) in zip(('cal_transport','cal_interface','cal_narrow'),cal)]
        probes += [(k,vb[k],lb[k]) for k in xx]
        probes += [(f'transport_rep{i}',v,l) for i,(_,v,l,_) in enumerate(audit)]
        graphrows.extend(dict(design=name,**r) for r in diagnostic(V,L,C,probes))
        sol,fs=timed(Recovery13,V@C,L@C,mesh,groups)
        (full,projected),ps=timed(sol.prepare_full,Ffun)
        guard=Vp@C
        fit[name+'_C']=C;fit[name+'_repair']=repair;fit[name+'_x']=x;fit[name+'_groups']=groups
        for mode in ml:
            m=name+'_'+mode
            if mode=='budget':(tr,co,logs),rs=timed(sol.solve_budget,full,projected,guard,bc,ba,repair)
            else:(tr,co,logs),rs=timed(sol.solve,projected,guard,bc,ba,repair,mode=='lower')
            fit[m+'_trace']=tr;fit[m+'_coefficients']=co
            slabrows.extend(dict(method=m,**r) for r in logs)
            z,dz=eval_trajectory(mesh,tr,co,TALL);zt,dzt=eval_trajectory(mesh,tr,co,qt)
            onstart=time.perf_counter()
            for law in xx:
                phi[law,name]=vb[law]@C
                pred[law][m]=ell[law]+phi[law,name]@z
                Rval[law,m]=phi[law,name]@dz+(lb[law]@C)@z+rl[law]
            # Online actual matrix products charge only fixed-grid operation;
            # separate repeated predictions measured on fixed batch.
            _,predsec=timed(lambda:ell['fixed']+(vb['fixed']@C)@z)
            nr=(vb['narrow']@C)@dzt+(lb['narrow']@C)@zt+nR
            pointrows.append(dict(method=m,law='narrow',max_abs_residual=float(abs(nr).max()),q99_state_peak=float(np.quantile(abs(nr).max(1),.99)),space_time_rms=float(np.sqrt(np.mean(nr*nr@qw)))))
            for rep,(mix,v,l,Rl) in enumerate(audit):
                R=(v@C)@dzt+(l@C)@zt+Rl
                pointrows.append(dict(method=m,law=f'transport_rep{rep}',max_abs_residual=float(abs(R).max()),q99_state_peak=float(np.quantile(abs(R).max(1),.99)),space_time_rms=float(np.sqrt(np.mean(R*R@qw)))))
                for r in estimate(P,mix,qt,qw,R,TIMES[1:]):estrows.append(dict(method=m,rep=rep,**r))
            off=bankcost+st+(calcost if name=='screened' else 0.)+basis_sec+source_cost+fs+ps+rs+(gbs+gts if mode!='free' else 0.)
            row=dict(method=m,design=name,mode=mode,rank=C.shape[1],rank_cap=37+2*len(ix),training_points=len(x),candidate_rows=1792 if name in ('adaptive','screened') else 1024,calibration_rows=384 if name=='screened' else 0,
                     design_seconds=bankcost,selection_seconds=sel if name in ('adaptive','screened') else 0.,basis_seconds=basis_sec,source_seconds=source_cost+ps,recovery_seconds=rs,
                     offline_seconds=off,online_seconds=online['fixed']+predsec,total_seconds=off+online['fixed']+predsec,
                     guard_max=max(r['guard_max'] for r in logs),audit_max=max(r['audit_max'] for r in logs),guard_fraction=float(np.mean([r['guard_fraction'] for r in logs])),audit_fraction=float(np.mean([r['audit_fraction'] for r in logs])))
            if mode=='budget':
                row.update(mean_alpha=float(np.mean([r['alpha'] for r in logs])),min_alpha=min(r['alpha'] for r in logs),
                    max_budget_ratio=max(r[f'accepted_law{k}']/max(r[f'free_law{k}'],1e-300) for r in logs for k in np.unique(groups)))
            rows.append(row)
        print(P.case,P.d,seed,name,'rank',C.shape[1],'complete',round(time.perf_counter()-start,1),flush=True)
    # All BRACE trajectories frozen; direct competitors use separate random seed
    # from the independent reference and the same fixed-grid state/time output.
    direct=[]
    x=xx['fixed']
    p,s=timed(lift_values,P,x,TALL);pred['fixed']['lift_only']=p
    direct.append(dict(method='lift_only',offline_seconds=0.,online_seconds=s,total_seconds=s))
    if P.case=='F4':
        for nz,ny in [(4,24),(8,40),(16,64),(24,96)]:
            m=f'direct_{nz}x{ny}';p,s=timed(lambda:np.column_stack([maximum_local_quadrature(P,x,t,nz,ny) for t in TALL]))
            pred['fixed'][m]=p;direct.append(dict(method=m,offline_seconds=0.,online_seconds=s,total_seconds=s,factor_order=nz,threshold_order=ny))
    elif P.case in ('F3','F5'):
        for power in (10,12,14):
            m=f'direct_rqmc_{power}x4';p,s=timed(lambda:np.column_stack([conditional_collective(P,x,t,2**power,4,seed+1410000)[0] for t in TALL]))
            pred['fixed'][m]=p;direct.append(dict(method=m,offline_seconds=0.,online_seconds=s,total_seconds=s,paths=2**power,reps=4))
    else:
        p,s=timed(lambda:np.column_stack([geometric_call(P,x,t) for t in TALL]));pred['fixed']['analytic']=p;direct.append(dict(method='analytic',offline_seconds=0.,online_seconds=s,total_seconds=s))
    # Persist frozen trajectories/predictions BEFORE reference calculation.
    stem=f'{P.case}_d{P.d}_{seed}'
    np.savez_compressed(out/(stem+'_fit.npz'),mesh=mesh,assets=ix,adaptive_b=ib,adaptive_n=inn,**fit)
    np.savez_compressed(out/(stem+'_pred.npz'),t=TALL,x_fixed=xx['fixed'],x_narrow=xx['narrow'],**{f'{law}__{m}':p for law in xx for m,p in pred[law].items()})
    print(P.case,P.d,seed,'predictions frozen; references',flush=True)
    ref={}
    power=16 if P.d>=100 else 15
    # Both laws same independent scramble stream, no training labels.
    for law,x in xx.items():
        (Y,U),rt=timed(ref_grid,P,x,seed+1420000,power);ref[law]=(Y,U,rt)
    for row in rows:
        m=row['method'];name=row['design']
        for law in xx:
            Y,U,_=ref[law];pr=project_metrics(Y,U,pred[law][m],ell[law],phi[law,name],Rval[law,m])
            pr.update(metrics(P,xx[law],TALL,pred[law][m]))
            row.update({k if law=='fixed' else 'narrow_'+k:v for k,v in pr.items()})
    for r in direct:r.update(evaluate(ref['fixed'][0],ref['fixed'][1],pred['fixed'][r['method']]))
    for r in estrows:
        j=np.searchsorted(TALL,r['tau']);err=rms(pred['fixed'][r['method']][:,j]-ref['fixed'][0][:,j])
        r.update(actual_rms=err,effectivity=r['transport_bound']/max(err,1e-300))
    np.savez_compressed(out/(stem+'_reference.npz'),t=TALL,**{f'{law}_{attr}':ref[law][i] for law in xx for i,attr in enumerate(('Y','U'))})
    for name,data in [('records',rows),('direct',direct),('graph',graphrows),('screen',screenrows),('slabs',slabrows),('transport',estrows),('pointwise',pointrows),('selection',selection),('actions',actrows),('source_actions',srcrows),('source_plan',source_rows)]:
        write_csv(out/(stem+'_'+name+'.csv'),[dict(case=P.case,d=P.d,seed=seed,**r) for r in data])
    write_csv(out/(stem+'_ref_cost.csv'),[dict(case=P.case,d=P.d,seed=seed,law=law,reference_seconds=ref[law][2],power=power if P.case in ('F3','F5') else 0,reps=8) for law in xx])
    print(P.case,P.d,seed,'DONE',round(time.perf_counter()-start,1),[(r['method'],round(r['relative_rms'],8),round(r['narrow_relative_rms'],8)) for r in rows],flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('--cases',nargs='+',default=['F4:8','F5:8','F5:50','F5:100']);p.add_argument('--seeds',type=int,nargs='+',default=[343,443,543]);p.add_argument('--output',type=Path,default=Path('stage13_results/main'));p.add_argument('--resume',action='store_true');a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    for case_d in a.cases:
        case,d=case_d.split(':');P=Model(case,int(d))
        for seed in a.seeds:
            if a.resume and (a.output/f'{case}_d{d}_{seed}_records.csv').exists():continue
            study(P,seed,a.output)
if __name__=='__main__':main()
