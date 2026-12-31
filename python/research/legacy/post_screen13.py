"""Exploratory final-space-only graph restriction. Motivation: raw
pre-screening can remove action-generating modes that do not themselves
survive the compressed span. Keep the entire frozen adaptive action
library, then restrict only its final anchored span. Same graph threshold,
same collocation points, no reference labels. Primary trial stays intact."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,csv,time,json
from pathlib import Path
import numpy as np
from scipy import linalg as la
from models import Model,TIMES
from run_stage13 import grids,interface,calibration,make_lift,lift_values,project_metrics
from graph13 import screen,diagnostic,graph
from verify_results11 import raw
from recover13 import Recovery13
from recover12 import BASE,AUDIT
from source12 import plan_edges,CachedSource12
from audit_trajectory10 import eval_trajectory
from estimator12 import TransportMixture,estimate,time_grid
from bounds9 import bounds,metrics
from run_stage6 import TALL,timed,write_csv,rms

def read(p):return list(csv.DictReader(open(p)))
def study(path,out):
    start=time.perf_counter();root=path.parent;stem=path.name.removesuffix('_fit.npz');case,d,seed=stem.split('_');P=Model(case,int(d[1:]));seed=int(seed)
    f=np.load(path);X=f['adaptive_x'];groups=f['adaptive_groups'];ix=f['assets'].tolist();mesh=f['mesh'];nsl=len(mesh)-1
    (V,L),vt=timed(raw,P,X,ix);cal=[];cal_sec=0.
    for x in calibration(P,seed):
        (v,l),sec=timed(raw,P,x,ix);cal.append((v,l));cal_sec+=sec
    e=np.eye(V.shape[1])[:,V.shape[1]-1-2*len(ix)]
    base=f['adaptive_C'];Atrain=graph(V,L)
    # Remove the embedded constant in coefficient space first; r-1 exact
    # complement columns prevent resurrection of a near-zero centered
    # constant by column scaling, and enforce the original rank ceiling.
    complement=la.null_space(((Atrain@e)@(Atrain@base))[None,:])
    (C,log),ct=timed(screen,V,L,cal,base@complement,e)
    assert C.shape[1]<=base.shape[1]
    repair=np.zeros(C.shape[1]);repair[-1]=np.linalg.norm(graph(V,L)@e)
    (sol),ft=timed(Recovery13,V@C,L@C,mesh,groups)
    st=time.perf_counter();lf=make_lift(P,X)
    if case=='F4':
        edges,_=plan_edges(make_lift(P,interface(P,32,seed+1400000)),5);ff=CachedSource12(lf,edges,5)
    else:ff=lambda t:-lf.fields(t)[1]
    full,projected=sol.prepare_full(ff);source_sec=time.perf_counter()-st
    xp=interface(P,128,seed+1370000);(gV,_),gs=timed(raw,P,xp,ix)
    tc=(mesh[:-1,None]+np.diff(mesh)[:,None]*BASE).ravel();ta=(mesh[:-1,None]+np.diff(mesh)[:,None]*AUDIT).ravel();tg=np.r_[tc,ta]
    gv,gt=timed(lift_values,P,xp,tg);b=bounds(P,xp,tg)[0]-gv
    bc=b[:,:len(tc)].reshape(len(xp),nsl,len(BASE)).transpose(1,0,2);ba=b[:,len(tc):].reshape(len(xp),nsl,len(AUDIT)).transpose(1,0,2);A=gV@C
    xx=grids(P,seed);raws={};ell={};rl={};online={}
    for law,x in xx.items():
        raws[law],bs=timed(raw,P,x,ix);ell[law],es=timed(lift_values,P,x,TALL);online[law]=bs+es;rl[law]=make_lift(P,x).fields(TALL)[1]
    qt,qw=time_grid(mesh,TIMES[1:],3)
    audit=[]
    for rep in range(2):
        mix=TransportMixture(P,64,seed+1390000+rep*10001);v,l=raw(P,mix.x,ix);R=make_lift(P,mix.x).fields(qt)[1];audit.append((mix,v,l,R))
    nR=make_lift(P,xx['narrow']).fields(qt)[1]
    probes=[(k,v,l) for k,(v,l) in zip(('cal_transport','cal_interface','cal_narrow'),cal)]+[(k,*raws[k]) for k in xx]+[(f'transport_rep{i}',v,l) for i,(_,v,l,_) in enumerate(audit)]
    dg=diagnostic(V,L,C,probes)
    fit=dict(C=C,repair=repair,mesh=mesh,assets=ix,x=X,groups=groups)
    rows=[];logs=[];est=[];pt=[];pred={law:{} for law in xx};rval={};phi={}
    old=next(r for r in read(root/(stem+'_records.csv')) if r['method']=='adaptive_free')
    for mode in ('free','lower','budget'):
        m='post_screen_'+mode
        if mode=='budget':(tr,co,gaps),rs=timed(sol.solve_budget,full,projected,A,bc,ba,repair)
        else:(tr,co,gaps),rs=timed(sol.solve,projected,A,bc,ba,repair,mode=='lower')
        fit[m+'_trace']=tr;fit[m+'_coefficients']=co;logs.extend(dict(method=m,**r) for r in gaps)
        z,dz=eval_trajectory(mesh,tr,co,TALL);zt,dzt=eval_trajectory(mesh,tr,co,qt)
        for law in xx:
            v,l=raws[law];phi[law]=v@C;pred[law][m]=ell[law]+phi[law]@z;rval[law,m]=rl[law]+phi[law]@dz+(l@C)@z
        _,on=timed(lambda:ell['fixed']+(raws['fixed'][0]@C)@z)
        # Deliberately conservative: charge full prior adaptive fit AND
        # standalone post-screen raw bank/calibration/source/new solve.
        off=float(old['offline_seconds'])+vt+cal_sec+ct+ft+source_sec+rs+(gs+gt if mode!='free' else 0.)
        row=dict(method=m,design='post_screen',mode=mode,rank=C.shape[1],rank_cap=37+2*len(ix),training_points=len(X),candidate_rows=int(old['candidate_rows']),calibration_rows=384,
          offline_seconds=off,online_seconds=online['fixed']+on,total_seconds=off+online['fixed']+on,
          guard_max=max(r['guard_max'] for r in gaps),audit_max=max(r['audit_max'] for r in gaps),guard_fraction=np.mean([r['guard_fraction'] for r in gaps]),audit_fraction=np.mean([r['audit_fraction'] for r in gaps]),screen_seconds=ct)
        if mode=='budget':
            row.update(mean_alpha=np.mean([r['alpha'] for r in gaps]),min_alpha=min(r['alpha'] for r in gaps),max_budget_ratio=max(r[f'accepted_law{k}']/max(r[f'free_law{k}'],1e-300) for r in gaps for k in np.unique(groups)))
        rows.append(row)
        def record(law,R):pt.append(dict(method=m,law=law,max_abs_residual=float(abs(R).max()),q99_state_peak=float(np.quantile(abs(R).max(1),.99)),space_time_rms=float(np.sqrt(np.mean((R*R)@qw)))))
        v,l=raws['narrow'];record('narrow',(v@C)@dzt+(l@C)@zt+nR)
        for rep,(mix,v,l,Rl) in enumerate(audit):
            R=(v@C)@dzt+(l@C)@zt+Rl;record(f'transport_rep{rep}',R)
            for r in estimate(P,mix,qt,qw,R,TIMES[1:]):est.append(dict(method=m,rep=rep,**r))
    # freeze new candidates before accessing archived (and already fixed) truth.
    np.savez_compressed(out/(stem+'_fit.npz'),**fit)
    np.savez_compressed(out/(stem+'_pred.npz'),t=TALL,x_fixed=xx['fixed'],x_narrow=xx['narrow'],**{f'{k}__{m}':v for k in xx for m,v in pred[k].items()})
    with np.load(root/(stem+'_reference.npz')) as ref:
        for row in rows:
            m=row['method']
            for law,x in xx.items():
                Y,U=ref[law+'_Y'],ref[law+'_U'];p=pred[law][m]
                a=project_metrics(Y,U,p,ell[law],phi[law],rval[law,m]);a.update(metrics(P,x,TALL,p))
                row.update({k if law=='fixed' else 'narrow_'+k:v for k,v in a.items()})
        for r in est:
            j=np.searchsorted(TALL,r['tau']);err=rms(pred['fixed'][r['method']][:,j]-ref['fixed_Y'][:,j]);r.update(actual_rms=err,effectivity=r['transport_bound']/max(err,1e-300))
    for name,data in [('records',rows),('graph',dg),('screen',[{k:json.dumps(v) if isinstance(v,list) else v for k,v in log.items()}]),('slabs',logs),('transport',est),('pointwise',pt)]:
        write_csv(out/(stem+'_'+name+'.csv'),[dict(case=P.case,d=P.d,seed=seed,**r) for r in data])
    print(stem,'post only',C.shape[1],round(time.perf_counter()-start,1),[(r['method'],r['relative_rms'],r['narrow_relative_rms']) for r in rows],flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('stage13_results/main'));p.add_argument('--output',type=Path,default=Path('stage13_results/post_screen'));p.add_argument('--resume',action='store_true');p.add_argument('--only',nargs='+');a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    for path in sorted(a.root.glob('*_fit.npz')):
        if a.only and not any(s in path.name for s in a.only):continue
        if a.resume and (a.output/path.name.replace('_fit.npz','_records.csv')).exists():continue
        if not (path.parent/path.name.replace('_fit.npz','_records.csv')).exists():continue
        study(path,a.output)
if __name__=='__main__':main()
