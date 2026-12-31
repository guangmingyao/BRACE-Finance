"""Verify final-only and transport design exploratory Stage 13 results,
Greek metrics and numerical propagation diagnostics."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse
from pathlib import Path
import numpy as np
from numpy.testing import assert_allclose
from models import Model,states,TIMES
from run_stage13 import grids,calibration,interface,make_lift,lift_values,project_metrics
from sampling5 import sample
from stress9 import stress_states
from verify_results11 import raw,deriv
from graph13 import diagnostic,graph
from recover13 import Recovery13
from recover12 import BASE,AUDIT
from source12 import plan_edges,CachedSource12
from audit_trajectory10 import eval_trajectory
from estimator12 import TransportMixture,estimate,time_grid
from run_stage6 import TALL,rms
from bounds9 import bounds,metrics
from shape10 import spot_derivatives,lift_greeks,shape_metrics
from paper1_core import time_basis
from verify_results13 import read,chk,check_dict
from propagation13 import propagation

def verify(path,root):
    folder=path.parent;stem=path.name.removesuffix('_fit.npz');case,d,seed=stem.split('_');P=Model(case,int(d[1:]));seed=int(seed)
    f=np.load(path);orig=np.load(root/path.name);archive=np.load(root/(stem+'_reference.npz'));pr=np.load(folder/(stem+'_pred.npz'))
    C=f['C'];X=f['x'];groups=f['groups'];ix=f['assets'].tolist();mesh=f['mesh'];r=f['repair']
    post='post_screen' in folder.name
    if post:assert np.array_equal(X,orig['adaptive_x']);assert C.shape[1]<=orig['adaptive_C'].shape[1]
    else:
        x=np.vstack((states(P.d,1024,seed+1300000)[:512],interface(P,128,seed+1310000),stress_states(P,128,seed+1320000),sample(P,256,seed+1335000,'transport')[0]))
        assert np.array_equal(x,X);assert np.array_equal(groups,np.r_[np.zeros(512,int),np.ones(128,int),np.full(128,2),np.full(256,3)])
    V,L=raw(P,X,ix);assert_allclose(V@C@r,1,atol=2e-6)
    sol=Recovery13(V@C,L@C,mesh,groups);qt,qw=time_grid(mesh,TIMES[1:],3)
    lf=make_lift(P,X)
    if case=='F4':
        e,_=plan_edges(make_lift(P,interface(P,32,seed+1400000)),5);ff=CachedSource12(lf,e,5)
    else:ff=lambda t:-lf.fields(t)[1]
    full,projected=sol.prepare_full(ff)
    cal=[raw(P,x,ix) for x in calibration(P,seed)]
    xx=grids(P,seed);raws={k:raw(P,x,ix) for k,x in xx.items()};ell={k:lift_values(P,x,TALL) for k,x in xx.items()};rl={k:make_lift(P,x).fields(TALL)[1] for k,x in xx.items()}
    xp=interface(P,128,seed+1370000);vg,lg=raw(P,xp,ix);A=vg@C
    tc=(mesh[:-1,None]+np.diff(mesh)[:,None]*BASE).ravel();ta=(mesh[:-1,None]+np.diff(mesh)[:,None]*AUDIT).ravel();tg=np.r_[tc,ta];nsl=len(mesh)-1
    g=bounds(P,xp,tg)[0]-lift_values(P,xp,tg)
    bc=g[:,:len(tc)].reshape(len(xp),nsl,len(BASE)).transpose(1,0,2);ba=g[:,len(tc):].reshape(len(xp),nsl,len(AUDIT)).transpose(1,0,2)
    TC=time_basis(BASE,6)[0];TA=time_basis(AUDIT,6)[0];end=time_basis(np.array([1.]),6)[0][0]
    aud=[]
    for rep in range(2):
        mix=TransportMixture(P,64,seed+1390000+rep*10001);v,l=raw(P,mix.x,ix);r0=make_lift(P,mix.x).fields(qt)[1];aud.append((mix,v,l,r0))
    nr=make_lift(P,xx['narrow']).fields(qt)[1]
    probes=[(k,*a) for k,a in zip(('cal_transport','cal_interface','cal_narrow'),cal)]+[(k,*raws[k]) for k in xx]+[(f'transport_rep{i}',v,l) for i,(_,v,l,_) in enumerate(aud)]
    gg=read(folder/(stem+'_graph.csv'))
    for r0 in diagnostic(V,L,C,probes):
        row=next(r for r in gg if r['law']==r0['law']);check_dict(row,r0)
        if post and r0['law'].startswith('cal_'):assert r0['spectral_ratio']<=np.sqrt(17)+2e-5
    rows=read(folder/(stem+'_records.csv'));ss=read(folder/(stem+'_slabs.csv'));est=read(folder/(stem+'_transport.csv'));pt=read(folder/(stem+'_pointwise.csv'));ne=nb=0
    for row in rows:
        m=row['method'];tr=f[m+'_trace'];co=f[m+'_coefficients'];assert C.shape[1]==int(row['rank'])<=int(row['rank_cap'])
        assert_allclose(tr[0],0,atol=1e-12);assert_allclose(tr[:-1]+co[:-1]@end,tr[1:],atol=1e-8)
        z,dz=eval_trajectory(mesh,tr,co,TALL);zt,dzt=eval_trajectory(mesh,tr,co,qt)
        for law,x in xx.items():
            assert np.array_equal(pr['x_'+law],x)
            v,l=raws[law];phi=v@C;p=ell[law]+phi@z;R=rl[law]+phi@dz+(l@C)@z
            assert_allclose(p,pr[law+'__'+m],atol=5e-9,rtol=2e-8)
            check=project_metrics(archive[law+'_Y'],archive[law+'_U'],p,ell[law],phi,R);check.update(metrics(P,x,TALL,p))
            check_dict(row,{k if law=='fixed' else 'narrow_'+k:v for k,v in check.items()})
        logs=[r for r in ss if r['method']==m];assert len(logs)==nsl
        for j,log in enumerate(logs):
            a,c=tr[j],co[j];g=np.maximum(bc[j]-A@(a[:,None]+c@TC.T),0);ga=np.maximum(ba[j]-A@(a[:,None]+c@TA.T),0)
            check_dict(log,dict(guard_max=g.max(),audit_max=ga.max(),guard_fraction=np.mean(g>1e-7),audit_fraction=np.mean(ga>1e-7)))
            if row['mode']=='budget':
                dt=mesh[j+1]-mesh[j];X0,U0,_=sol.cache[round(dt,15)]
                rhs=(np.sqrt(sol.wt[:,None])*(projected[j]-sol.B@a[:,None]).T).ravel()
                c0=(X0@(U0.T@rhs)).reshape(sol.p,sol.r).T
                R0=sol.V@(c0@sol.D.T/dt)+sol.L@(a[:,None]+c0@sol.T.T)-full[j]
                R1=sol.V@(c@sol.D.T/dt)+sol.L@(a[:,None]+c@sol.T.T)-full[j]
                for k in np.unique(groups):
                    r0=np.sqrt(np.mean((R0[groups==k]**2)@sol.wt));r1=np.sqrt(np.mean((R1[groups==k]**2)@sol.wt))
                    chk(log[f'free_law{k}'],r0,atol=2e-8);chk(log[f'accepted_law{k}'],r1,atol=2e-8);assert r1<=1.1*r0+2e-8;nb+=1
                g0=np.maximum(bc[j]-A@(a[:,None]+c0@TC.T),0);assert rms(g)<=rms(g0)+1e-8
        def peak(law,R):
            q=next(q for q in pt if q['method']==m and q['law']==law)
            check_dict(q,dict(max_abs_residual=abs(R).max(),q99_state_peak=np.quantile(abs(R).max(1),.99),space_time_rms=np.sqrt(np.mean((R*R)@qw))))
        v,l=raws['narrow'];peak('narrow',(v@C)@dzt+(l@C)@zt+nr)
        for rep,(mix,v,l,r0) in enumerate(aud):
            R=(v@C)@dzt+(l@C)@zt+r0;peak(f'transport_rep{rep}',R)
            for e in estimate(P,mix,qt,qw,R,TIMES[1:]):
                old=next(q for q in est if q['method']==m and int(q['rep'])==rep and float(q['tau'])==e['tau']);check_dict(old,e)
                j=np.searchsorted(TALL,e['tau']);err=rms(pr['fixed__'+m][:,j]-archive['fixed_Y'][:,j]);chk(old['actual_rms'],err);chk(old['effectivity'],e['transport_bound']/max(err,1e-300));ne+=1
    print(stem,folder.name,'verified',len(rows),'trajectories;',ne,'transport;',nb,'budget law/slabs',flush=True)
    return len(rows),ne,nb

def check_greeks(root=Path('stage13_results')):
    rows=read(root/'greeks/records.csv');sh=read(root/'greeks/shape.csv');n=0
    for path in sorted((root/'greeks').glob('*.npz')):
        name=path.stem;case,d,seed,law=name.split('_');P=Model(case,int(d[1:]));seed=int(seed);stem=f'{case}_{d}_{seed}'
        main=np.load(root/'main'/(stem+'_fit.npz'));post=root/'post_screen'/(stem+'_fit.npz');post=np.load(post) if post.exists() else None
        td=root/'transport_design'/(stem+'_fit.npz');td=np.load(td) if td.exists() else None
        f=np.load(path);ix=main['assets'].tolist();assets=f['assets'].tolist();sel=[ix.index(i) for i in assets]
        dv,hv=deriv(P,f['x'],ix);ed,eg=lift_greeks(make_lift(P,f['x']),f['t'],ix);Y=f['Y'];U=f['U']
        for m in [k for k in f.files if k not in ('x','t','assets','Y','U')]:
            src=post if m.startswith('post_screen') else td if m.startswith('transport_design') else main
            C=src['C'] if src is not main else main[m.split('_')[0]+'_C'];z,_=eval_trajectory(src['mesh'],src[m+'_trace'],src[m+'_coefficients'],f['t'])
            D,G=spot_derivatives(f['x'],ix,dv@(C@z),hv@(C@z));D+=ed;G+=eg
            val=np.stack((D[:,sel],G[:,sel]),-1);assert_allclose(val,f[m],rtol=2e-7,atol=1e-8)
            s=next(r for r in sh if r['case']==case and int(r['d'])==P.d and int(r['seed'])==seed and r['law']==law and r['method']==m)
            check_dict(s,shape_metrics(P,f['x'],f['t'],assets,D[:,sel],G[:,sel]))
            for j,i in enumerate(assets):
                for k,t in enumerate(f['t']):
                    r=next(r for r in rows if r['case']==case and int(r['d'])==P.d and int(r['seed'])==seed and r['law']==law and r['method']==m and int(r['asset'])==i and float(r['tau'])==t)
                    den=np.maximum(np.sqrt(np.mean(Y[:,j,k,:]**2,axis=0)),1e-300);error=np.sqrt(np.mean((val[:,j,k,:]-Y[:,j,k,:])**2,axis=0))/den
                    chk(r['delta_rms'],error[0]);chk(r['gamma_rms'],error[1]);n+=1
    print('Verified Greek metric and analytic trajectory rows:',n,flush=True)

def check_propagation(root=Path('stage13_results')):
    rr=read(root/'propagation/records.csv');n=0
    for r in rr:
        if not ((r['case']=='F4' and r['seed']=='343') or (r['case']=='F5' and r['d']=='50' and r['seed']=='443') or (r['case']=='F5' and r['d']=='100' and r['seed']=='343')):continue
        P=Model(r['case'],int(r['d']));stem=f"{r['case']}_d{r['d']}_{r['seed']}_fit.npz";name=r['design']
        if name in ('post_screen','transport_design'):
            f=np.load(root/name/stem);C=f['C'];x=f['x'];g=f['groups']
        else:f=np.load(root/'main'/stem);C=f[name+'_C'];x=f[name+'_x'];g=f[name+'_groups']
        V,L=raw(P,x,f['assets'].tolist());a,_=propagation(V@C,L@C,f['mesh'],g);check_dict(r,a);n+=1
    print('Verified critical-seed actual slab-map diagnostics:',n,flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('stage13_results/main'));p.add_argument('--folder',type=Path,default=Path('stage13_results/post_screen'));p.add_argument('--only',nargs='+');p.add_argument('--aux',action='store_true');a=p.parse_args()
    if a.aux:check_greeks();check_propagation();return
    tot=np.zeros(3,int)
    for path in sorted(a.folder.glob('*_fit.npz')):
        if a.only and not any(s in path.name for s in a.only):continue
        tot+=verify(path,a.root)
    print('VERIFIED FOLLOWUP TOTAL trajectories, transported, budget law/slabs:',tot.tolist())
if __name__=='__main__':main()
