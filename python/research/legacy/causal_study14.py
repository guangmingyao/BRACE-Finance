"""Exploratory causal gate on frozen F5 primary spaces. No reference prices
are accessed until the new trajectories/predictions have been saved."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,time
from pathlib import Path
import numpy as np
from numpy.testing import assert_allclose
from models import Model,TIMES
from run_stage13 import grids,interface,make_lift,lift_values,project_metrics
from run_stage14 import source_full
from verify_results11 import raw
from verify_results13 import read,check_dict
from recover13 import Recovery13
from recover12 import BASE,AUDIT
from causal14 import Causal14
from bounds9 import bounds,metrics
from estimator12 import TransportMixture,time_grid,estimate
from audit_trajectory10 import eval_trajectory
from run_stage6 import TALL,rms,timed,write_csv

def run(path,out,verify=False):
    start=time.perf_counter();stem=path.name.removesuffix('_fit.npz');case,d,seed=stem.split('_');P=Model(case,int(d[1:]));seed=int(seed)
    f=np.load(path);ix=f['assets'].tolist();mesh=f['mesh'];xx=grids(P,seed)
    uv={k:raw(P,x,ix) for k,x in xx.items()};ell={k:lift_values(P,x,TALL) for k,x in xx.items()};rl={k:make_lift(P,x).fields(TALL)[1] for k,x in xx.items()}
    xp=interface(P,128,seed+1370000);vg,lg=raw(P,xp,ix)
    tc=(mesh[:-1,None]+np.diff(mesh)[:,None]*BASE).ravel();ta=(mesh[:-1,None]+np.diff(mesh)[:,None]*AUDIT).ravel();tg=np.r_[tc,ta]
    gap=bounds(P,xp,tg)[0]-lift_values(P,xp,tg);bc=gap[:,:len(tc)].reshape(128,60,len(BASE)).transpose(1,0,2);ba=gap[:,len(tc):].reshape(128,60,len(AUDIT)).transpose(1,0,2)
    qt,qw=time_grid(mesh,TIMES[1:],3);aud=[]
    for i in range(2):
        mix=TransportMixture(P,64,seed+1390000+10001*i);v,l=raw(P,mix.x,ix);r=make_lift(P,mix.x).fields(qt)[1];aud.append((mix,v,l,r))
    nr=make_lift(P,xx['narrow']).fields(qt)[1]
    parent=read(path.with_name(stem+'_records.csv'));rows=[];slabs=[];est=[];point=[];fit={'mesh':mesh,'assets':ix};pred={k:{} for k in xx};rval={};phi={}
    if verify:
        orig=np.load(out/(stem+'_fit.npz'));op=np.load(out/(stem+'_pred.npz'))
        rr=read(out/(stem+'_records.csv'));sr=read(out/(stem+'_slabs.csv'));er=read(out/(stem+'_transport.csv'));pt=read(out/(stem+'_pointwise.csv'))
    for design in ('uniform','fixed','adaptive'):
        C=f[design+'_C'];x=f[design+'_x'];g=f[design+'_groups'];(V,L),rs=timed(raw,P,x,ix)
        sol,fs=timed(Recovery13,V@C,L@C,mesh,g)
        (full,_,_),ts=timed(source_full,P,x,seed,sol);projected,ps=timed(lambda:np.array([sol.Q.T@(sol.sw[:,None]*a) for a in full]))
        st,sg=timed(Causal14,sol);dd=st.diagnostics()
        fit[design+'_C']=C;fit[design+'_x']=x;fit[design+'_groups']=g
        m=design+'_causal'
        (tr,co,logs),rec=timed(st.solve,full,projected,vg@C,bc,ba,'gate')
        fit[m+'_trace']=tr;fit[m+'_coefficients']=co;slabs.extend(dict(method=m,**q) for q in logs)
        z,dz=eval_trajectory(mesh,tr,co,TALL);zt,dzt=eval_trajectory(mesh,tr,co,qt)
        for law,(v,l) in uv.items():
            phi[law,m]=v@C;pred[law][m]=ell[law]+phi[law,m]@z
            rval[law,m]=phi[law,m]@dz+(l@C)@z+rl[law]
        for i,(mix,v,l,r) in enumerate(aud):
            R=(v@C)@dzt+(l@C)@zt+r
            est.extend(dict(method=m,rep=i,**q) for q in estimate(P,mix,qt,qw,R,TIMES[1:]))
            point.append(dict(method=m,law=f'transport_rep{i}',space_time_rms=float(np.sqrt(np.mean(R*R@qw))),max_abs_residual=float(np.max(abs(R)))))
        v,l=uv['narrow'];R=(v@C)@dzt+(l@C)@zt+nr
        point.append(dict(method=m,law='narrow',space_time_rms=float(np.sqrt(np.mean(R*R@qw))),max_abs_residual=float(np.max(abs(R)))))
        _,online=timed(lambda:lift_values(P,xx['fixed'],TALL)+(raw(P,xx['fixed'],ix)[0]@C)@z)
        base=float(next(r['offline_seconds'] for r in parent if r['method']==design+'_free'))
        # Conservative follow-up: full parent fit plus recomputed rows, source,
        # factorization and causal gate cost; inference timed from scratch.
        off=base+rs+fs+ts+ps+sg+rec
        rows.append(dict(method=m,design=design,mode='causal',rank=C.shape[1],rank_cap=37+2*len(ix),training_points=len(x),parent_fit_seconds=base,gate_seconds=sg,offline_seconds=off,online_seconds=online,total_seconds=off+online,
            guard_max=max(q['guard_max'] for q in logs),audit_max=max(q['audit_max'] for q in logs),max_endpoint_repair_defect=max(q['guard_endpoint_defect'] for q in logs),**dd))
        assert dd['interval_log10']<=1+1e-9
        if verify:
            assert np.array_equal(C,orig[design+'_C'])
            assert_allclose(tr,orig[m+'_trace'],atol=1e-9,rtol=1e-8);assert_allclose(co,orig[m+'_coefficients'],atol=1e-9,rtol=1e-8)
            assert_allclose(tr[0],0,atol=1e-12);assert_allclose(tr[:-1]+co[:-1]@sol.end,tr[1:],rtol=1e-8,atol=1e-9)
            for a,b in zip([v for v in sr if v['method']==m],logs):check_dict(a,b)
    if not verify:
        np.savez_compressed(out/(stem+'_fit.npz'),**fit)
        np.savez_compressed(out/(stem+'_pred.npz'),t=TALL,**{f'x_{k}':x for k,x in xx.items()},**{f'{law}__{m}':p for law in xx for m,p in pred[law].items()})
    ref=np.load(path.with_name(stem+'_reference.npz'))
    for row in rows:
        m=row['method']
        for law,x in xx.items():
            q=project_metrics(ref[law+'_Y'],ref[law+'_U'],pred[law][m],ell[law],phi[law,m],rval[law,m]);q.update(metrics(P,x,TALL,pred[law][m]));row.update({k if law=='fixed' else 'narrow_'+k:v for k,v in q.items()})
            if verify:assert_allclose(pred[law][m],op[law+'__'+m],rtol=1e-8,atol=1e-10)
        if verify:
            q=next(q for q in rr if q['method']==m)
            # Timings are not deterministic; verify all other fields.
            check_dict(q,{k:v for k,v in row.items() if not k.endswith('seconds')})
    for q in est:
        j=np.searchsorted(TALL,q['tau']);e=rms(pred['fixed'][q['method']][:,j]-ref['fixed_Y'][:,j]);q.update(actual_rms=e,effectivity=q['transport_bound']/max(e,1e-300))
        if verify:check_dict(next(a for a in er if a['method']==q['method'] and int(a['rep'])==q['rep'] and float(a['tau'])==q['tau']),q)
    if verify:
        for q in point:check_dict(next(a for a in pt if a['method']==q['method'] and a['law']==q['law']),q)
        print(stem,'verified causal',len(rows),len(est),flush=True)
    else:
        for name,rr0 in [('records',rows),('slabs',slabs),('transport',est),('pointwise',point)]:
            write_csv(out/(stem+'_'+name+'.csv'),[dict(case=case,d=P.d,seed=seed,**z) for z in rr0])
        print(stem,'causal',round(time.perf_counter()-start,1),[(q['method'],round(q['relative_rms'],7),q['changed_slabs']) for q in rows],flush=True)
    return len(rows),len(est)
def main():
    a=argparse.ArgumentParser();a.add_argument('--root',type=Path,default=Path('stage14_results/main'));a.add_argument('--out',type=Path,default=Path('stage14_results/causal'));a.add_argument('--only',nargs='+',default=['F5_d8','F5_d50','F5_d100']);a.add_argument('--verify',action='store_true');a.add_argument('--resume',action='store_true');p=a.parse_args();p.out.mkdir(exist_ok=True,parents=True);n=nt=0
    for path in sorted(p.root.glob('*_fit.npz')):
        if not any(x in path.name for x in p.only) or not path.with_name(path.name.replace('_fit.npz','_records.csv')).exists():continue
        if p.resume and (p.out/path.name.replace('_fit.npz','_records.csv')).exists():continue
        a,b=run(path,p.out,p.verify);n+=a;nt+=b
    print('TOTAL causal trajectories, transport:',n,nt)
if __name__=='__main__':main()
