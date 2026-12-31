"""Recompute Stage 13 results from frozen trajectories and exact benchmark
operators. No price truth used to select/recover a direction. The verifier
uses the original sampling seeds to reconstruct grids and replay budgets."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,csv,json
from pathlib import Path
import numpy as np
from numpy.testing import assert_allclose
from scipy import linalg as la
from models import Model,states,TIMES
from run_stage13 import grids,calibration,interface,make_lift,lift_values,project_metrics,ref_grid
from verify_results11 import raw
from stress9 import stress_states
from graph13 import diagnostic,graph
from recover13 import Recovery13
from recover12 import BASE,AUDIT
from audit_trajectory10 import eval_trajectory
from source12 import plan_edges,CachedSource12
from estimator12 import TransportMixture,estimate,time_grid
from run_stage6 import TALL,rms,evaluate
from bounds9 import bounds,metrics
from paper1_core import time_basis
from max8 import maximum_local_quadrature
from collective7 import conditional_collective
from references import geometric_call

def read(p):return list(csv.DictReader(open(p)))
def chk(a,b,atol=5e-9,rtol=3e-7):assert_allclose(float(a),float(b),atol=atol,rtol=rtol)
def check_dict(r,d):
    for k,v in d.items():
        if k in r and r[k]!='':
            if isinstance(v,str):assert r[k]==v
            else:chk(r[k],v)

def expected_design(P,seed,fit):
    X=states(P.d,1024,seed+1300000);base=X[:512]
    b0=interface(P,128,seed+1310000);n0=stress_states(P,128,seed+1320000)
    b=np.vstack([interface(P,n,seed+1311000+100*i) for i,n in enumerate((128,256,128))])
    n=np.vstack([stress_states(P,k,seed+1321000+100*i) for i,k in enumerate((128,256,128))])
    ib,inn=fit['adaptive_b'],fit['adaptive_n']
    for k in (ib,inn):assert len(k)==128 and len(np.unique(k))==128 and k.min()>=0 and k.max()<512
    f=np.vstack((base,b0,n0,b[:128],n[:128]));a=np.vstack((base,b0,n0,b[ib],n[inn]))
    return X,f,a,b,n

def verify_trial(path,full=True):
    root=path.parent;stem=path.name.removesuffix('_fit.npz')
    case,d,seed=stem.split('_');P=Model(case,int(d[1:]));seed=int(seed)
    fit=np.load(path);p=np.load(root/(stem+'_pred.npz'));ref=np.load(root/(stem+'_reference.npz'))
    assert np.array_equal(p['t'],TALL) and np.array_equal(ref['t'],TALL)
    ix=fit['assets'].tolist();mesh=fit['mesh'];rows=read(root/(stem+'_records.csv'))
    direct=read(root/(stem+'_direct.csv'));graphrows=read(root/(stem+'_graph.csv'))
    slabs=read(root/(stem+'_slabs.csv'));ests=read(root/(stem+'_transport.csv'));point=read(root/(stem+'_pointwise.csv'))
    ses=read(root/(stem+'_selection.csv'));assert len(ses)==256
    for j,tag in enumerate(('adaptive_b','adaptive_n')):
        assert np.array_equal(fit[tag],[int(r['index']) for r in ses if int(r['pool'])==j])
    x0,xf,xa,_,_=expected_design(P,seed,fit)
    for k,X in [('uniform',x0),('fixed',xf),('adaptive',xa),('screened',xa)]:
        assert np.array_equal(fit[k+'_x'],X)
    xx=grids(P,seed);raws={};ell={};rl={};refd={}
    for law,x in xx.items():
        assert np.array_equal(p['x_'+law],x);raws[law]=raw(P,x,ix);ell[law]=lift_values(P,x,TALL);rl[law]=make_lift(P,x).fields(TALL)[1]
        refd[law]=(ref[law+'_Y'],ref[law+'_U'])
        assert_allclose(refd[law][0][:,0],P.payoff(x),atol=1e-14)
        if full:
            # True independent reference recomputation on four points and
            # all times; protects against reference/path/label mixups.
            power=16 if P.d>=100 else 15
            y,u=ref_grid(P,x[:4],seed+1420000,power)
            assert_allclose(y,refd[law][0][:4],rtol=2e-10,atol=1e-11)
            assert_allclose(u,refd[law][1][:4],rtol=1e-5,atol=5e-13)
    # Cost metrics recomputation, true direct competitors on four rows.
    for r in direct:
        m=r['method'];check_dict(r,evaluate(*refd['fixed'],p['fixed__'+m]))
        chk(r['total_seconds'],r['online_seconds']);assert float(r['offline_seconds'])==0
        if full:
            x=xx['fixed'][:4]
            if m=='lift_only':y=lift_values(P,x,TALL)
            elif m=='analytic':y=np.column_stack([geometric_call(P,x,t) for t in TALL])
            elif P.case=='F4':
                nz,ny=int(r['factor_order']),int(r['threshold_order']);y=np.column_stack([maximum_local_quadrature(P,x,t,nz,ny) for t in TALL])
            else:y=np.column_stack([conditional_collective(P,x,t,int(r['paths']),int(r['reps']),seed+1410000)[0] for t in TALL])
            assert_allclose(y,p['fixed__'+m][:4],atol=1e-10,rtol=3e-8)
    # Graph and budget checks need raw training operators; reuse adaptive bank.
    trains={key:raw(P,x,ix) for key,x in [('uniform',x0),('fixed',xf),('adaptive',xa)]};trains['screened']=trains['adaptive']
    cal=[raw(P,x,ix) for x in calibration(P,seed)]
    xp=interface(P,128,seed+1370000);Vp,Lp=raw(P,xp,ix)
    tc=(mesh[:-1,None]+np.diff(mesh)[:,None]*BASE).ravel();ta=(mesh[:-1,None]+np.diff(mesh)[:,None]*AUDIT).ravel();tg=np.r_[tc,ta];nsl=len(mesh)-1
    g=bounds(P,xp,tg)[0]-lift_values(P,xp,tg)
    bc=g[:,:len(tc)].reshape(len(xp),nsl,len(BASE)).transpose(1,0,2)
    ba=g[:,len(tc):].reshape(len(xp),nsl,len(AUDIT)).transpose(1,0,2)
    qt,qw=time_grid(mesh,TIMES[1:],3)
    T,_=time_basis(np.array([1.]),6);end=T[0];TC,_=time_basis(BASE,6);TA,_=time_basis(AUDIT,6)
    aud=[]
    if full:
        for rep in range(2):
            mix=TransportMixture(P,64,seed+1390000+rep*10001);v,l=raw(P,mix.x,ix);r=make_lift(P,mix.x).fields(qt)[1];aud.append((mix,v,l,r))
        nr=make_lift(P,xx['narrow']).fields(qt)[1]
    num_budget=0;num_est=0;maxrat=0.;maxtrace=0.
    for name,(V,L) in trains.items():
        C=fit[name+'_C'];repair=fit[name+'_repair'];assert np.isfinite(C).all()
        assert_allclose(V@C@repair,1,atol=2e-6)
        probes=[(k,v,l) for k,(v,l) in zip(('cal_transport','cal_interface','cal_narrow'),cal)]
        probes += [(k,*raws[k]) for k in xx]+[(f'transport_rep{i}',v,l) for i,(_,v,l,_) in enumerate(aud)]
        for r in diagnostic(V,L,C,probes):
            old=next(q for q in graphrows if q['design']==name and q['law']==r['law']);check_dict(old,r)
            if name=='screened' and r['law'].startswith('cal_'):assert r['spectral_ratio']<=np.sqrt(17)+2e-5
        if name=='screened':
            assert_allclose(graph(V@C,L@C).T@graph(V@C,L@C),np.eye(C.shape[1]),atol=2e-5)
        group=fit[name+'_groups'];Vt=V@C;Lt=L@C;A=Vp@C
        sol=None
        if full and name in ('fixed','screened'):
            sol=Recovery13(Vt,Lt,mesh,group)
            lf=make_lift(P,fit[name+'_x'])
            if case=='F4':
                edges,_=plan_edges(make_lift(P,interface(P,32,seed+1400000)),5);ff=CachedSource12(lf,edges,5)
            else:ff=lambda t:-lf.fields(t)[1]
            fullF,proj=sol.prepare_full(ff)
        for r in [r for r in rows if r['design']==name]:
            m=r['method'];tr=fit[m+'_trace'];co=fit[m+'_coefficients']
            assert C.shape[1]==int(r['rank'])<=int(r['rank_cap'])
            assert np.max(abs(tr[0]))<1e-12
            dif=tr[:-1]+co[:-1]@end-tr[1:];maxtrace=max(maxtrace,float(np.max(abs(dif))))
            assert_allclose(dif,0,atol=1e-8)
            z,dz=eval_trajectory(mesh,tr,co,TALL);zt,dzt=eval_trajectory(mesh,tr,co,qt)
            for law,x in xx.items():
                v,l=raws[law];phi=v@C
                pred=ell[law]+phi@z;R=rl[law]+phi@dz+(l@C)@z
                assert_allclose(pred,p[law+'__'+m],atol=5e-9,rtol=2e-8)
                check=project_metrics(*refd[law],pred,ell[law],phi,R);check.update(metrics(P,x,TALL,pred))
                check_dict(r,{k if law=='fixed' else 'narrow_'+k:v for k,v in check.items()})
            logs=[x for x in slabs if x['method']==m];assert len(logs)==nsl
            for j,log in enumerate(logs):
                a,c=tr[j],co[j];g=np.maximum(bc[j]-A@(a[:,None]+c@TC.T),0);ga=np.maximum(ba[j]-A@(a[:,None]+c@TA.T),0)
                check_dict(log,dict(guard_max=g.max(),audit_max=ga.max(),guard_fraction=np.mean(g>1e-7),audit_fraction=np.mean(ga>1e-7)))
                if sol is not None and r['mode']=='budget':
                    dt=mesh[j+1]-mesh[j];X,U,_=sol.cache[round(dt,15)]
                    rhs=(np.sqrt(sol.wt[:,None])*(proj[j]-sol.B@a[:,None]).T).ravel()
                    c0=(X@(U.T@rhs)).reshape(sol.p,sol.r).T
                    R0=Vt@(c0@sol.D.T/dt)+Lt@(a[:,None]+c0@sol.T.T)-fullF[j]
                    Ra=Vt@(c@sol.D.T/dt)+Lt@(a[:,None]+c@sol.T.T)-fullF[j]
                    for k in np.unique(group):
                        u=np.sqrt(np.mean((R0[group==k]**2)@sol.wt));v=np.sqrt(np.mean((Ra[group==k]**2)@sol.wt))
                        chk(log[f'free_law{k}'],u,atol=2e-8);chk(log[f'accepted_law{k}'],v,atol=2e-8)
                        assert v<=1.1*u+2e-8
                        if u>1e-12:maxrat=max(maxrat,v/u)
                        num_budget+=1
                    g0=np.maximum(bc[j]-A@(a[:,None]+c0@TC.T),0)
                    chk(log['free_guard_rms'],rms(g0));chk(log['accepted_guard_rms'],rms(g))
                    assert rms(g)<=rms(g0)+1e-8
            def check_point(law,R):
                old=next(q for q in point if q['method']==m and q['law']==law)
                check_dict(old,dict(max_abs_residual=abs(R).max(),q99_state_peak=np.quantile(abs(R).max(1),.99),space_time_rms=np.sqrt(np.mean((R*R)@qw))))
            if full:
                v,l=raws['narrow'];check_point('narrow',(v@C)@dzt+(l@C)@zt+nr)
                for rep,(mix,v,l,r0) in enumerate(aud):
                    R=(v@C)@dzt+(l@C)@zt+r0;check_point(f'transport_rep{rep}',R)
                    for e in estimate(P,mix,qt,qw,R,TIMES[1:]):
                        old=next(q for q in ests if q['method']==m and int(q['rep'])==rep and float(q['tau'])==e['tau'])
                        check_dict(old,e);jj=np.searchsorted(TALL,e['tau']);err=rms(p['fixed__'+m][:,jj]-refd['fixed'][0][:,jj]);chk(old['actual_rms'],err);chk(old['effectivity'],e['transport_bound']/max(err,1e-300));num_est+=1
            chk(r['total_seconds'],float(r['offline_seconds'])+float(r['online_seconds']))
    print(stem,'verified',len(rows),'trajectories;',len(direct),'direct;',num_est,'transport observations;',num_budget,'budget law/slabs; max ratio',maxrat,'trace',maxtrace,flush=True)
    return len(rows),len(direct),num_est,num_budget

def main():
    a=argparse.ArgumentParser();a.add_argument('--root',type=Path,default=Path('stage13_results/main'));a.add_argument('--fast',action='store_true',help='skip fresh numerical reference/transport/budget replay');a.add_argument('--only',nargs='+');p=a.parse_args()
    paths=sorted(p.root.glob('*_fit.npz'));total=np.zeros(4,int)
    for x in paths:
        if p.only and not any(a in x.name for a in p.only):continue
        if not (x.parent/x.name.replace('_fit.npz','_records.csv')).exists():continue
        total+=verify_trial(x,not p.fast)
    print('VERIFIED TOTAL trajectories, direct, transported, budget law/slabs:',total.tolist())
if __name__=='__main__':main()
