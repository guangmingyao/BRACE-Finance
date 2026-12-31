"""Exploratory post-diagnostic remediation: same n=1024 spatial rows,
mixture design 512 target + 256 interface/tie + 256 narrow top-pair states.
Equal deliberate design weights, NOT claimed unbiased for the target law.
No failing audit point, validation reference, or exact price used in fitting.
All inherited operator columns, shifted actions, rank goal and space-time
residual solver unchanged. Additional narrow-grid and transported audit.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import numpy as np
from models import Model,states,TIMES
from run_stage12 import calc_basis
from stress9 import stress_states
from sampling5 import sample
from proxy12 import PartialMaxLift
from source12 import plan_edges,CachedSource12
from recovery8 import mesh8
from recover12 import Recovery12,BASE,AUDIT
from verify_results11 import raw
from audit_trajectory10 import eval_trajectory
from run_stage6 import TALL,evaluate,timed,write_csv,rms
from bounds9 import bounds,metrics
from estimator12 import TransportMixture,estimate
from max8 import maximum_local_quadrature

def main():
    P=Model('F4',8);out=Path('stage12_results/stabilized');out.mkdir(exist_ok=True);rows=[];audits=[];tailrows=[]
    for seed in (42,142,242):
        mesh=mesh8('dyadic');nsl=len(mesh)-1
        x=np.vstack((states(8,512,seed),sample(P,256,seed+610000,'interface-tie')[0],stress_states(P,256,seed+620000)))
        w=np.ones(len(x));xs=states(8,128,seed+200000)
        (V,L,C,repair),bt=timed(calc_basis,P,x,w,xs);solver,ft=timed(Recovery12,V,L,w,mesh)
        xv=states(8,256,seed+100000);xf=states(8,512,seed+1120000);xq=stress_states(P,32,seed+790000);xt=stress_states(P,256,seed+1310000)
        grids=dict(frozen=xv,fresh=xf,stress=xq,narrow=xt);raws={};bsec={}
        for k,xx in grids.items():
            (vv,ll),bsec[k]=timed(raw,P,xx,list(range(8)));raws[k]=vv@C
        xp,_=sample(P,128,seed+400000,'interface-tie');xi,_=sample(P,32,seed+450000,'interface-tie')
        (vg,_),gb=timed(raw,P,xp,list(range(8)));A=vg@C
        tc=(mesh[:-1,None]+np.diff(mesh)[:,None]*BASE).ravel();ta=(mesh[:-1,None]+np.diff(mesh)[:,None]*AUDIT).ravel();tg=np.r_[tc,ta];lb=bounds(P,xp,tg)[0]
        traj={};predict={k:{} for k in grids};lr={}
        for theta in (0.,.75):
            tag=f't{int(theta*100):02d}';mk=lambda y:PartialMaxLift(P,y,theta,4,40,True)
            (edges,_),pt=timed(plan_edges,mk(xi),5);cache,st=timed(CachedSource12,mk(x),edges,5);F,ft2=timed(solver.prepare,cache)
            g,gt=timed(mk(xp).values,tg);bb=lb-g;bc=bb[:,:len(tc)].reshape(128,nsl,4).transpose(1,0,2);ba=bb[:,len(tc):].reshape(128,nsl,4).transpose(1,0,2)
            ell={};es={}
            for k,xx in grids.items():ell[k],es[k]=timed(mk(xx).values,TALL)
            for mode in ('free','lower'):
                m=tag+'_stable_'+mode;(tr,cs,logs),rt=timed(solver.solve,F,A,bc,ba,repair,mode=='lower')
                z,_=eval_trajectory(mesh,tr,cs,TALL)
                for k in grids:predict[k][m]=ell[k]+raws[k]@z
                traj[m+'_trace']=tr;traj[m+'_coefficients']=cs
                off=bt+ft+pt+st+ft2+rt+(gb+gt if mode=='lower' else 0.)
                rows.append(dict(seed=seed,method=m,rank=C.shape[1],training=len(x),offline_seconds=off,online_seconds=bsec['frozen']+es['frozen'],guard_max=max(r['guard_max'] for r in logs),audit_max=max(r['audit_max'] for r in logs)))
            print(seed,tag,'fit done',flush=True)
        stem=f'F4_d8_{seed}.npz'
        # Targeted new narrow grid: compare the frozen original trajectories too.
        with np.load(Path('stage12_results/f4')/stem) as old:
            vv,_=raw(P,xt,list(range(8)));phi=vv@old['C']
            for tag in ('t00','t75'):
                ell=PartialMaxLift(P,xt,int(tag[1:])/100,4,40,True).values(TALL)
                for mode in ('free','lower'):
                    m=tag+'_'+mode;z,_=eval_trajectory(old['mesh'],old[m+'_trace'],old[m+'_coefficients'],TALL);predict['narrow'][m]=ell+phi@z
        # Freeze all fitted predictions first.
        refs={}
        for k,path in [('frozen',Path('stage11_results/f4')/stem),('fresh',Path('stage12_results/fresh')/stem),('stress',Path('stage11_results/f4')/('stress_'+stem))]:
            with np.load(path) as f:
                assert np.array_equal(f['x'],grids[k]);refs[k]=(f['Y'],f['U'])
        y=np.column_stack([maximum_local_quadrature(P,xt,t,32,96) for t in TALL]);y0=np.column_stack([maximum_local_quadrature(P,xt,t,24,96) for t in TALL]);refs['narrow']=(y,abs(y-y0))
        for r in rows[-4:]:
            m=r['method'];r.update(evaluate(*refs['frozen'],predict['frozen'][m]),**metrics(P,xv,TALL,predict['frozen'][m]))
            for k in ('fresh','stress','narrow'):
                r[k+'_relative_rms']=evaluate(*refs[k],predict[k][m])['relative_rms']
            r['total_seconds']=r['offline_seconds']+r['online_seconds']
            print(seed,m,r['relative_rms'],r['narrow_relative_rms'],flush=True)
        for m,p in predict['narrow'].items():tailrows.append(dict(seed=seed,method=m,**evaluate(y,abs(y-y0),p),**metrics(P,xt,TALL,p)))
        np.savez_compressed(out/stem,C=C,mesh=mesh,x=xv,t=TALL,Y=refs['frozen'][0],U=refs['frozen'][1],**predict['frozen'],**traj)
        for k in ('fresh','stress','narrow'):
            np.savez_compressed(out/(k+'_'+stem),x=grids[k],t=TALL,Y=refs[k][0],U=refs[k][1],**predict[k])
        write_csv(out/'records.csv',rows);write_csv(out/'narrow.csv',tailrows)
        # Independent matched 512-state transport audit; same order-5 time grid
        # as refined audit, plus frozen state with earlier spike appears naturally.
        for rep in (0,1):
            f=np.load(Path('stage12_results/estimator_refined')/f'new_f4_F4_d8_{seed}_r{rep}.npz');mix=TransportMixture(P,128,seed+980000+rep*10001+21001);assert np.array_equal(mix.x,f['x'])
            qt,qw=f['qt'],f['qw'];v,l=raw(P,mix.x,list(range(8)));v=v@C;l=l@C;Rlift=PartialMaxLift(P,mix.x,.75,4,40,True).residual(qt);data={}
            for mode in ('free','lower'):
                m='t75_stable_'+mode;z,dz=eval_trajectory(mesh,traj[m+'_trace'],traj[m+'_coefficients'],qt);R=v@dz+l@z+Rlift;data[m]=R
                e=predict['frozen'][m]-refs['frozen'][0]
                for i,r in enumerate(estimate(P,mix,qt,qw,R,TIMES[1:])):
                    jj=np.searchsorted(TALL,TIMES[i+1]);err=rms(e[:,jj])
                    audits.append(dict(seed=seed,rep=rep,method=m,**r,actual_rms=err,effectivity=r['transport_bound']/max(err,1e-300),max_point_residual=float(np.max(abs(R[:,qt<TIMES[i+1]])))))
            print(seed,'transport rep',rep,'complete',flush=True)
            np.savez_compressed(out/f'transport_{seed}_r{rep}.npz',x=mix.x,qt=qt,qw=qw,**data);f.close();write_csv(out/'transport.csv',audits)
if __name__=='__main__':main()
