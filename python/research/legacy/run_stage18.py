"""Frozen Stage 18 prospective paired trial. Run from the package root."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,json,time
from pathlib import Path
import numpy as np
from models import Model,states
from run_stage11 import aset
from run_stage13 import grids,interface,make_lift,ref_grid,project_metrics
from run_stage15 import basis15,raw_labels,FULL,free_trajectory
from run_stage17 import graded_mesh
from verify_results11 import raw
from stress9 import stress_states
from sampling5 import sample
from source12 import plan_edges,CachedSource12
from recover12 import Recovery12
from global18 import Global18
from stability18 import march_diagnostic
from audit_trajectory10 import eval_trajectory
from paper1_core import time_basis
from run_stage6 import TALL,timed,rms,write_csv
from bounds9 import metrics

PROTOCOL=json.loads(Path(__file__).with_name('protocol18.json').read_text())
PROBE_TIMES=np.unique(np.r_[10.**np.linspace(-5.3,-.03,24),np.linspace(.017,.993,24)])

def training(P,seed):
    # Exact fixed design in design14, omitting unused candidate generation.
    return np.vstack([states(P.d,1024,seed+1300000)[:512],interface(P,128,seed+1310000),
        stress_states(P,128,seed+1320000),interface(P,128,seed+1311000),stress_states(P,128,seed+1321000)])

def variants(P):
    ns=(60,) if P.case in ('F1','F2','F3') else (30,60,120)
    out=[(f'{m}{J}',J,'fixed',m) for J in ns for m in ('march','global')]
    if P.case=='F5' and P.d==100:out += [(f'transport{J}',J,'transport','march') for J in (60,120)]
    return out

def source(P,x,seed):
    if P.case=='F4':
        edges,_=plan_edges(make_lift(P,interface(P,32,seed+1400000)),5)
        return CachedSource12(make_lift(P,x),edges,5)
    l=make_lift(P,x);return lambda tt:-l.fields(tt)[1]

def quad_resid(v,l,mesh,q,wt,tr,co,full):
    t=(mesh[:-1,None]+np.diff(mesh)[:,None]*q).ravel()
    z,dz=eval_trajectory(mesh,tr,co,t)
    r=(v@dz+l@z-full).reshape(len(v),len(mesh)-1,len(q))
    return np.sqrt(np.einsum('ijk,j,k->',r*r,np.diff(mesh),wt)/len(v))

def study(P,seed,out):
    stem=f'{P.case}_d{P.d}_{seed}';t0=time.perf_counter();ix=aset(P)
    x,xsec=timed(training,P,seed);(V,L),vsec=timed(raw,P,x,ix)
    xs=states(P.d,128,seed+1330000);(Vs,Ls),ssec=timed(raw,P,xs,ix)
    (C,counts),bsec=timed(basis15,P,x,V,L,xs,Vs,Ls,len(ix),raw_labels(P,xs),FULL)
    designs={'fixed':(x,V@C,L@C,0.)}
    if P.case=='F5' and P.d==100:
        def ext():
            xt=sample(P,256,seed+1335000,'transport')[0];vt,lt=raw(P,xt,ix)
            return np.vstack((x[:768],xt)),np.vstack((V[:768]@C,vt@C)),np.vstack((L[:768]@C,lt@C))
        (xt,vt,lt),ts=timed(ext);designs['transport']=(xt,vt,lt,ts)
    xx=grids(P,seed);ev={};on={}
    for law,e in xx.items():
        (v,l),s=timed(raw,P,e,ix);(ell,R),z=timed(make_lift(P,e).fields,TALL)
        ev[law]=(v@C,l@C,ell,R);on[law]=s+z
    audits={}
    for law,e in [('ordinary',states(P.d,64,seed+1860000)),('transported',sample(P,64,seed+1870000,'transport')[0])]:
        v,l=raw(P,e,ix);audits[law]=(v@C,l@C,make_lift(P,e).fields(PROBE_TIMES)[1])
    fns={};fnsecs={}
    for key,(X,v,l,cost) in designs.items():fns[key],fnsecs[key]=timed(source,P,X,seed)
    # Shared audit mesh 120 even for regressions; rectangular quadrature
    # uses the exact same F values for all configurations in a design.
    from scipy.special import roots_legendre
    q,wt=roots_legendre(14);q=(q+1)/2;wt=wt/2
    fulls={};fsecs={}
    for design in designs:
        for J in sorted({120}|{J for _,J,ky,_ in variants(P) if ky==design}):
            mesh=graded_mesh(J);tt=(mesh[:-1,None]+np.diff(mesh)[:,None]*q).ravel()
            fulls[design,J],fsecs[design,J]=timed(fns[design],tt)
    preds={};fits={'C':C,'assets':ix};rows=[];diags=[];resids={};objectives={}
    for name,J,design,method in variants(P):
        mesh=graded_mesh(J);X,v,l,extra=designs[design]
        sol,facsec=timed(Recovery12 if method=='march' else Global18,v,l,np.ones(len(X)),mesh,6)
        np.testing.assert_array_equal(sol.q,q)
        F=fulls[design,J]
        force,projsec=timed(lambda:np.array([sol.Q.T@(sol.sw[:,None]*a) for a in F.reshape(len(X),J,len(q)).transpose(1,0,2)]))
        (tr,co),recsec=timed(free_trajectory,sol,force) if method=='march' else timed(sol.solve,force)
        fits.update({name+'_trace':tr,name+'_coefficients':co})
        cont=np.max(abs(tr[1:]-(tr[:-1]+co[:-1]@sol.end)),initial=0.)
        assert cont<1e-9 and np.max(abs(tr[0]))==0.
        obj=quad_resid(v,l,mesh,q,wt,tr,co,F)
        # Evaluate each trajectory on the same 120-slab quadrature.
        mf=graded_mesh(120);tt=(mf[:-1,None]+np.diff(mf)[:,None]*q).ravel()
        z,dz=eval_trajectory(mesh,tr,co,tt)
        rr=(v@dz+l@z-fulls[design,120]).reshape(len(v),120,len(q))
        common=np.sqrt(np.einsum('ijk,j,k->',rr*rr,np.diff(mf),wt)/len(v))
        diagnostics={}
        if method=='march' and P.case in ('F4','F5'):
            diagnostics,log=march_diagnostic(sol)
            diags.extend(dict(case=P.case,d=P.d,seed=seed,method=name,**a) for a in log)
        (z,dz),evsec=timed(eval_trajectory,mesh,tr,co,TALL)
        for law,(vv,ll,ell,R) in ev.items():
            y,esec=timed(lambda:ell+vv@z)
            preds[law+'__'+name]=y;resids[law,name]=vv@dz+ll@z+R
            if law=='fixed':online=on[law]+evsec+esec
        z,dz=eval_trajectory(mesh,tr,co,PROBE_TIMES)
        probe={law+'_probe_residual':rms(vv@dz+ll@z+R) for law,(vv,ll,R) in audits.items()}
        offline=xsec+vsec+ssec+bsec+extra+fnsecs[design]+fsecs[design,J]+facsec+projsec+recsec
        row=dict(case=P.case,d=P.d,seed=seed,method=name,design=design,solver=method,slabs=J,rank=C.shape[1],
            sampled_residual=obj,common_residual=common,continuity=cont,
            state_seconds=xsec,bank_seconds=vsec,selection_seconds=ssec,basis_seconds=bsec,transport_seconds=extra,
            source_seconds=fnsecs[design]+fsecs[design,J]+projsec,factor_seconds=facsec,solve_seconds=recsec,
            offline_seconds=offline,online_seconds=online,total_seconds=offline+online,**probe,**diagnostics)
        rows.append(row);objectives[name]=obj
        if method=='global':assert obj <= objectives[f'march{J}']*(1+1e-8)+1e-12, (name,obj,objectives[f'march{J}'])
        print(stem,name,'obj',f'{obj:.4g}','common',f'{common:.4g}','gain',diagnostics.get('peak_value_prefix_gain'), 'secs',round(time.perf_counter()-t0,1),flush=True)
    # Freeze all prediction arrays, before any price reference is evaluated.
    np.savez_compressed(out/(stem+'_fit.npz'),**fits)
    np.savez_compressed(out/(stem+'_pred.npz'),t=TALL,**{'x_'+law:x for law,x in xx.items()},**preds)
    write_csv(out/(stem+'_diagnostics.csv'),diags)
    ref={}
    for law,e in xx.items():ref[law]=ref_grid(P,e,seed+1880000,16 if P.d==100 else 15)
    np.savez_compressed(out/(stem+'_reference.npz'),t=TALL,**{f'{law}_{tag}':ys[i] for law,ys in ref.items() for i,tag in enumerate(('Y','U'))})
    for r in rows:
        name=r['method']
        for law,(vv,ll,ell,R) in ev.items():
            y=preds[law+'__'+name]
            np.testing.assert_allclose(y[:,0],P.payoff(xx[law]),atol=1e-12,rtol=1e-12)
            q=project_metrics(*ref[law],y,ell,vv,resids[law,name]);q.update(metrics(P,xx[law],TALL,y))
            r.update({k if law=='fixed' else 'narrow_'+k:v for k,v in q.items()})
    write_csv(out/(stem+'_records.csv'),rows)
    print('DONE',stem,[(r['method'],round(r['relative_rms'],7)) for r in rows], 'secs',round(time.perf_counter()-t0,1),flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('case');a.add_argument('seed',type=int);a.add_argument('--out',type=Path,default=Path('stage18_results/records'));p=a.parse_args()
    assert p.seed in PROTOCOL['seeds'][p.case]
    c,d=p.case.split(':');p.out.mkdir(parents=True,exist_ok=True);study(Model(c,int(d)),p.seed,p.out)
