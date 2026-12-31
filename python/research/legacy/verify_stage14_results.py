"""Independently rebuild Stage14 recovery systems and replay saved results."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,csv
from pathlib import Path
import numpy as np
from numpy.testing import assert_allclose
from models import Model,states,TIMES
from run_stage14 import MODES,source_full
from run_stage13 import grids,calibration,interface,make_lift,lift_values,project_metrics,ref_grid
from verify_results13 import expected_design,chk,check_dict,read
from verify_results11 import raw
from recover13 import Recovery13
from stabilize14 import Stabilizer14
from recover12 import BASE,AUDIT
from graph13 import diagnostic
from bounds9 import bounds,metrics
from estimator12 import TransportMixture,estimate,time_grid
from audit_trajectory10 import eval_trajectory
from run_stage6 import TALL,rms,evaluate
from max8 import maximum_local_quadrature
from collective7 import conditional_collective
from references import geometric_call

def verify(path,fast=False,confirmation=False):
    root=path.parent;stem=path.name.removesuffix('_fit.npz');case,d,seed=stem.split('_');P=Model(case,int(d[1:]));seed=int(seed)
    f=np.load(path);p=np.load(root/(stem+'_pred.npz'));ref=np.load(root/(stem+'_reference.npz'))
    if confirmation:
        assert np.array_equal(f['adaptive_C'],f['transport_C'])
    else:
        assert np.array_equal(f['uniform_C'],f['petrov_C'])
        assert np.array_equal(f['fixed_x'],f['petrov_x'])
    assert np.array_equal(p['t'],TALL) and np.array_equal(ref['t'],TALL)
    x0,xf,xa,b,n=expected_design(P,seed,f)
    if confirmation:
        from sampling5 import sample
        xt=np.vstack((xa[:768],sample(P,256,seed+1335000,'transport')[0]))
        assert np.array_equal(f['adaptive_x'],xa) and np.array_equal(f['transport_x'],xt)
    else:
        for k,x in [('uniform',x0),('petrov',xf),('fixed',xf),('adaptive',xa)]:
            assert np.array_equal(f[k+'_x'],x)
    selection=read(root/(stem+'_selection.csv'));assert len(selection)==256
    for i,k in enumerate(('adaptive_b','adaptive_n')):
        assert np.array_equal(f[k],[int(q['index']) for q in selection if int(q['pool'])==i])
    mesh=f['mesh'];ix=f['assets'].tolist();assert len(mesh)==61
    rows=read(root/(stem+'_records.csv'));ss=read(root/(stem+'_slabs.csv'));gg=read(root/(stem+'_graph.csv'));aa=read(root/(stem+'_attempts.csv'));trr=read(root/(stem+'_transport.csv'));pp=read(root/(stem+'_pointwise.csv'));dd=read(root/(stem+'_direct.csv'))
    xx=grids(P,seed);uv={};ell={};rl={};truth={}
    for law,x in xx.items():
        assert np.array_equal(x,p['x_'+law]);uv[law]=raw(P,x,ix);ell[law]=lift_values(P,x,TALL);rl[law]=make_lift(P,x).fields(TALL)[1]
        Y,U=ref[law+'_Y'],ref[law+'_U'];truth[law]=(Y,U);assert_allclose(Y[:,0],P.payoff(x),atol=1e-13)
        if not fast:
            y,u=ref_grid(P,x[:4],seed+1420000,16 if P.d>=100 else 15)
            assert_allclose(y,Y[:4],atol=1e-11,rtol=2e-10);assert_allclose(u,U[:4],atol=5e-13,rtol=1e-5)
    for q in dd:
        m=q['method'];check_dict(q,evaluate(*truth['fixed'],p['fixed__'+m]))
        chk(q['total_seconds'],q['online_seconds']);assert float(q['offline_seconds'])==0.
        if not fast:
            x=xx['fixed'][:4]
            if m=='lift_only':y=lift_values(P,x,TALL)
            elif m=='analytic':y=np.column_stack([geometric_call(P,x,t) for t in TALL])
            elif P.case=='F4':y=np.column_stack([maximum_local_quadrature(P,x,t,int(q['factor_order']),int(q['threshold_order'])) for t in TALL])
            else:y=np.column_stack([conditional_collective(P,x,t,int(q['paths']),int(q['reps']),seed+1410000)[0] for t in TALL])
            assert_allclose(y,p['fixed__'+m][:4],atol=1e-10,rtol=3e-8)
    trains={k:raw(P,x,ix) for k,x in [('uniform',x0),('fixed',xf),('adaptive',xa)]}
    if confirmation:trains['transport']=raw(P,xt,ix)
    cal=[raw(P,x,ix) for x in calibration(P,seed)]
    xp=interface(P,128,seed+1370000);Vp,Lp=raw(P,xp,ix)
    tc=(mesh[:-1,None]+np.diff(mesh)[:,None]*BASE).ravel();ta=(mesh[:-1,None]+np.diff(mesh)[:,None]*AUDIT).ravel();tg=np.r_[tc,ta]
    gap=bounds(P,xp,tg)[0]-lift_values(P,xp,tg);bc=gap[:,:len(tc)].reshape(len(xp),60,len(BASE)).transpose(1,0,2);ba=gap[:,len(tc):].reshape(len(xp),60,len(AUDIT)).transpose(1,0,2)
    qt,qw=time_grid(mesh,TIMES[1:],3);aud=[]
    for i in range(2):
        mix=TransportMixture(P,64,seed+1390000+10001*i);v,l=raw(P,mix.x,ix);r=make_lift(P,mix.x).fields(qt)[1] if not fast else None;aud.append((mix,v,l,r))
    nr=make_lift(P,xx['narrow']).fields(qt)[1] if not fast else None
    source={};total=0;budget=0;nest=0;gated=0
    modes_all={'adaptive':['free','gate'],'transport':['free','gate']} if confirmation else MODES
    for name,modes in modes_all.items():
        key='fixed' if name=='petrov' else name
        C=f[name+'_C'];V,L=trains[key];groups=f[name+'_groups'];assert C.shape[1]<=37+2*len(ix)
        Vbasis,Lbasis=trains['uniform' if name=='petrov' else 'adaptive' if name=='transport' else name]
        assert_allclose(Vbasis@C@f[name+'_repair'],1,atol=2e-6)
        # The inherited repair vector is validated on its construction law;
        # on Petrov rows it need not represent an exact constant. No Stage14
        # gate or endpoint-nullspace guard uses the repair vector.
        sol=Recovery13(V@C,L@C,mesh,groups);st=Stabilizer14(sol)
        attempts=[q for q in aa if q['design']==name];assert len(attempts)==len(st.attempts)
        for q,b0 in zip(attempts,st.attempts):check_dict(q,b0)
        probes=[(k,v,l) for k,(v,l) in zip(('cal_transport','cal_interface','cal_narrow'),cal)]+[(k,*val) for k,val in uv.items()]+[(f'transport_rep{i}',v,l) for i,(_,v,l,_) in enumerate(aud)]
        for q in diagnostic(V,L,C,probes):check_dict(next(z for z in gg if z['design']==name and z['law']==q['law']),q)
        if not fast:
            if key not in source:
                source[key]=source_full(P,f[name+'_x'],seed,sol)[0]
            full=source[key];projected=np.array([sol.Q.T@(sol.sw[:,None]*f0) for f0 in full])
        dg0=st.diagnostics(False);dg1=st.diagnostics(True)
        for mode in modes:
            m=name+'_'+mode;q=next(z for z in rows if z['method']==m)
            assert int(q['rank'])==C.shape[1] and int(q['training_points'])==1024
            check_dict(q,dg0 if mode=='free' else dg1)
            if mode!='free':
                assert float(q['interval_log10'])<=1+1e-9;gated+=1
            tr=f[m+'_trace'];co=f[m+'_coefficients'];assert_allclose(tr[0],0,atol=1e-12)
            # Catastrophic baselines require relative continuity check as well.
            assert_allclose(tr[:-1]+co[:-1]@sol.end,tr[1:],atol=1e-10,rtol=1e-10)
            if mode=='gate_budget':
                assert_allclose(tr,f['adaptive_gate_trace'],atol=1e-8,rtol=1e-8)
                assert_allclose(tr+co@sol.end,f['adaptive_gate_trace']+f['adaptive_gate_coefficients']@sol.end,atol=1e-8,rtol=1e-8)
            if not fast:
                tt,cc,logs=st.solve(full,projected,Vp@C,bc,ba,mode)
                assert_allclose(tt,tr,rtol=1e-8,atol=1e-9);assert_allclose(cc,co,rtol=1e-8,atol=1e-9)
                # Budget recomputation from accepted coefficients,
                # same incoming and fresh gated continuation.
                for a,z in zip([r for r in ss if r['method']==m],logs):
                    check_dict(a,z)
                    if mode=='gate_budget':
                        for i in np.unique(groups):
                            assert z[f'accepted_law{i}']<=1.10000001*z[f'free_law{i}']+1e-10;budget+=1
            z,dz=eval_trajectory(mesh,tr,co,TALL)
            for law,(v,l) in uv.items():
                price=ell[law]+(v@C)@z;R=(v@C)@dz+(l@C)@z+rl[law]
                assert_allclose(price,p[law+'__'+m],atol=1e-9,rtol=3e-8)
                vals=project_metrics(*truth[law],price,ell[law],v@C,R);vals.update(metrics(P,xx[law],TALL,price))
                check_dict(q,{k if law=='fixed' else 'narrow_'+k:b for k,b in vals.items()})
            chk(q['total_seconds'],float(q['offline_seconds'])+float(q['online_seconds']))
            if not fast:
                z,dz=eval_trajectory(mesh,tr,co,qt)
                for i,(mix,v,l,r0) in enumerate(aud):
                    R=(v@C)@dz+(l@C)@z+r0
                    for b0 in estimate(P,mix,qt,qw,R,TIMES[1:]):
                        a=next(a for a in trr if a['method']==m and int(a['rep'])==i and float(a['tau'])==b0['tau'])
                        j=np.searchsorted(TALL,b0['tau']);err=rms(p['fixed__'+m][:,j]-truth['fixed'][0][:,j])
                        check_dict(a,dict(**b0,actual_rms=err,effectivity=b0['transport_bound']/max(err,1e-300)));nest+=1
                    check_dict(next(a for a in pp if a['method']==m and a['law']==f'transport_rep{i}'),dict(max_abs_residual=float(np.max(abs(R))),space_time_rms=float(np.sqrt(np.mean(R*R@qw)))))
                v,l=uv['narrow'];R=(v@C)@dz+(l@C)@z+nr
                check_dict(next(a for a in pp if a['method']==m and a['law']=='narrow'),dict(max_abs_residual=float(np.max(abs(R))),space_time_rms=float(np.sqrt(np.mean(R*R@qw)))))
            total+=1
    print(stem,'verified',total,'trajectory',gated,'gated',len(dd),'direct',nest,'transport',budget,'law/slabs',flush=True)
    return np.array([total,gated,len(dd),nest,budget])

def main():
    a=argparse.ArgumentParser();a.add_argument('--root',type=Path,default=Path('stage14_results/main'));a.add_argument('--only',nargs='+');a.add_argument('--fast',action='store_true');a.add_argument('--confirmation',action='store_true');p=a.parse_args()
    tot=np.zeros(5,int)
    for path in sorted(p.root.glob('*_fit.npz')):
        if p.only and not any(k in path.name for k in p.only):continue
        tot+=verify(path,p.fast,p.confirmation)
    print("VERIFIED TOTAL trajectories, gated, direct, transport, law/slabs:",tot.tolist(),flush=True)
if __name__=='__main__':main()
