"""Verify all exploratory Stage14 fixed-gate, constant and transport variants."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse
from pathlib import Path
import numpy as np
from numpy.testing import assert_allclose
from models import Model,states,TIMES
from run_stage13 import grids,interface,make_lift,lift_values,project_metrics,calibration
from run_stage14 import source_full
from followup14 import explicit_constant
from sampling5 import sample
from stress9 import stress_states
from verify_results11 import raw
from verify_results13 import read,check_dict,chk
from recover13 import Recovery13
from stabilize14 import Stabilizer14
from recover12 import BASE,AUDIT
from graph13 import diagnostic
from bounds9 import bounds,metrics
from audit_trajectory10 import eval_trajectory
from estimator12 import TransportMixture,time_grid,estimate
from run_stage6 import TALL,rms
MODES={'fixed':['gate','gate_budget'],'exact_petrov':['free','gate'],'exact_adaptive':['free','gate'],'transport_test':['free','gate','gate_budget']}
def verify(path,root):
    folder=path.parent;stem=path.name.removesuffix('_fit.npz');case,d,seed=stem.split('_');P=Model(case,int(d[1:]));seed=int(seed)
    f=np.load(path);orig=np.load(root/path.name);pr=np.load(folder/(stem+'_pred.npz'));ref=np.load(root/(stem+'_reference.npz'))
    ix=f['assets'].tolist();mesh=f['mesh'];assert np.array_equal(mesh,orig['mesh'])
    rawx={k:raw(P,orig[k+'_x'],ix) for k in ['uniform','fixed','adaptive']}
    xtr=np.vstack((states(P.d,1024,seed+1300000)[:512],interface(P,128,seed+1310000),stress_states(P,128,seed+1320000),sample(P,256,seed+1335000,'transport')[0]))
    assert np.array_equal(xtr,f['transport_test_x']);rawtr=raw(P,xtr,ix)
    assert np.array_equal(f['fixed_C'],orig['fixed_C']);assert np.array_equal(f['transport_test_C'],orig['adaptive_C'])
    for k,b in [('exact_petrov','uniform'),('exact_adaptive','adaptive')]:
        C=f[k+'_C'];assert C.shape==orig[b+'_C'].shape
        assert_allclose(C,explicit_constant(*rawx[b],orig[b+'_C'],len(ix)),atol=1e-9,rtol=1e-8)
        e=np.zeros(len(C));e[len(e)-2*len(ix)-1]=1
        assert_allclose(C@f[k+'_repair'],e,atol=1e-14)
    xx=grids(P,seed);uv={k:raw(P,x,ix) for k,x in xx.items()};ell={k:lift_values(P,x,TALL) for k,x in xx.items()};rl={k:make_lift(P,x).fields(TALL)[1] for k,x in xx.items()}
    for k,x in xx.items():assert np.array_equal(pr['x_'+k],x)
    cal=[raw(P,x,ix) for x in calibration(P,seed)]
    xp=interface(P,128,seed+1370000);vg,lg=raw(P,xp,ix)
    tc=(mesh[:-1,None]+np.diff(mesh)[:,None]*BASE).ravel();ta=(mesh[:-1,None]+np.diff(mesh)[:,None]*AUDIT).ravel();tg=np.r_[tc,ta]
    gap=bounds(P,xp,tg)[0]-lift_values(P,xp,tg);bc=gap[:,:len(tc)].reshape(128,60,len(BASE)).transpose(1,0,2);ba=gap[:,len(tc):].reshape(128,60,len(AUDIT)).transpose(1,0,2)
    qt,qw=time_grid(mesh,TIMES[1:],3);aud=[]
    for i in range(2):
        mix=TransportMixture(P,64,seed+1390000+10001*i);v,l=raw(P,mix.x,ix);r=make_lift(P,mix.x).fields(qt)[1];aud.append((mix,v,l,r))
    nr=make_lift(P,xx['narrow']).fields(qt)[1]
    rows=read(folder/(stem+'_records.csv'));ss=read(folder/(stem+'_slabs.csv'));trr=read(folder/(stem+'_transport.csv'));pt=read(folder/(stem+'_pointwise.csv'));gg=read(folder/(stem+'_graph.csv'));const=read(folder/(stem+'_constant.csv'))
    source={};n=ng=nb=nt=0
    for k,modes in MODES.items():
        key='fixed' if k in ('fixed','exact_petrov') else 'adaptive' if k=='exact_adaptive' else 'transport'
        x=f[k+'_x'];C=f[k+'_C'];groups=f[k+'_groups'];V,L=rawtr if key=='transport' else rawx[key]
        assert C.shape[1]<=37+2*len(ix)
        if key!='transport':assert np.array_equal(x,orig[key+'_x']);assert np.array_equal(groups,orig[key+'_groups'])
        else:assert np.array_equal(groups,np.r_[np.zeros(512,int),np.ones(128,int),np.full(128,2),np.full(256,3)])
        r=f[k+'_repair']
        for law,(v,l) in [('test',(V,L)),*uv.items()]:
            val=float(np.max(abs(v@C@r-1)));op=float(np.max(abs(l@C@r-P.r)))
            check_dict(next(q for q in const if q['design']==k and q['law']==law),dict(value_defect=val,operator_defect=op))
            if k.startswith('exact_'):assert val<1e-12 and op<1e-12,(val,op)
        probes=[(z,*w) for z,w in zip(('cal_transport','cal_interface','cal_narrow'),cal)]+[(z,*w) for z,w in uv.items()]
        for q in diagnostic(V,L,C,probes):check_dict(next(b for b in gg if b['design']==k and b['law']==q['law']),q)
        sol=Recovery13(V@C,L@C,mesh,groups);st=Stabilizer14(sol)
        if key not in source:source[key]=source_full(P,x,seed,sol)[0]
        full=source[key];projected=np.array([sol.Q.T@(sol.sw[:,None]*a) for a in full])
        di0=st.diagnostics(False);di1=st.diagnostics(True)
        for mode in modes:
            m=k+'_'+mode;q=next(q for q in rows if q['method']==m);check_dict(q,di0 if mode=='free' else di1)
            if mode!='free':assert float(q['interval_log10'])<=1+1e-9;ng+=1
            a=f[m+'_trace'];co=f[m+'_coefficients'];assert_allclose(a[0],0,atol=1e-12);assert_allclose(a[:-1]+co[:-1]@sol.end,a[1:],atol=1e-9,rtol=1e-9)
            aa,cc,logs=st.solve(full,projected,vg@C,bc,ba,mode)
            assert_allclose(a,aa,rtol=1e-8,atol=1e-9);assert_allclose(co,cc,rtol=1e-8,atol=1e-9)
            if mode=='gate_budget':
                assert_allclose(a,f[k+'_gate_trace'],atol=1e-8,rtol=1e-8)
                assert_allclose(a+co@sol.end,f[k+'_gate_trace']+f[k+'_gate_coefficients']@sol.end,atol=1e-8,rtol=1e-8)
            for a0,b in zip([a0 for a0 in ss if a0['method']==m],logs):
                check_dict(a0,b)
                if mode=='gate_budget':
                    for i in np.unique(groups):
                        assert b[f'accepted_law{i}']<=1.10000001*b[f'free_law{i}']+1e-10;nb+=1
            z,dz=eval_trajectory(mesh,a,co,TALL)
            for law,(v,l) in uv.items():
                y=ell[law]+(v@C)@z;R=(v@C)@dz+(l@C)@z+rl[law]
                assert_allclose(y,pr[law+'__'+m],atol=1e-10,rtol=1e-8)
                q0=project_metrics(ref[law+'_Y'],ref[law+'_U'],y,ell[law],v@C,R);q0.update(metrics(P,xx[law],TALL,y));check_dict(q,{b if law=='fixed' else 'narrow_'+b:v0 for b,v0 in q0.items()})
            z,dz=eval_trajectory(mesh,a,co,qt)
            for i,(mix,v,l,r0) in enumerate(aud):
                R=(v@C)@dz+(l@C)@z+r0
                for b in estimate(P,mix,qt,qw,R,TIMES[1:]):
                    j=np.searchsorted(TALL,b['tau']);err=rms(pr['fixed__'+m][:,j]-ref['fixed_Y'][:,j])
                    check_dict(next(a0 for a0 in trr if a0['method']==m and int(a0['rep'])==i and float(a0['tau'])==b['tau']),dict(**b,actual_rms=err,effectivity=b['transport_bound']/max(err,1e-300)));nt+=1
                check_dict(next(a0 for a0 in pt if a0['method']==m and a0['law']==f'transport_rep{i}'),dict(space_time_rms=float(np.sqrt(np.mean(R*R@qw))),max_abs_residual=float(np.max(abs(R)))))
            v,l=uv['narrow'];R=(v@C)@dz+(l@C)@z+nr
            check_dict(next(a0 for a0 in pt if a0['method']==m and a0['law']=='narrow'),dict(space_time_rms=float(np.sqrt(np.mean(R*R@qw))),max_abs_residual=float(np.max(abs(R)))))
            chk(q['total_seconds'],float(q['offline_seconds'])+float(q['online_seconds']));n+=1
    print(stem,'verified followup',n,ng,nt,nb,flush=True)
    return np.array([n,ng,nt,nb])
def main():
    a=argparse.ArgumentParser();a.add_argument('--folder',type=Path,default=Path('stage14_results/followup'));a.add_argument('--root',type=Path,default=Path('stage14_results/main'));a.add_argument('--only',nargs='+');p=a.parse_args();tot=np.zeros(4,int)
    for path in sorted(p.folder.glob('*_fit.npz')):
        if p.only and not any(k in path.name for k in p.only):continue
        tot+=verify(path,p.root)
    print('VERIFIED FOLLOWUP TOTAL trajectories, gated, transport, law/slabs:',tot.tolist())
if __name__=='__main__':main()
