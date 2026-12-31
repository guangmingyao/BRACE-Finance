"""F4 partial-correlation lifts, fixed trial space, fixed collocation budget.
No reference prices accessed until all candidates and quadrature outputs freeze."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,time,json
from pathlib import Path
import numpy as np
from scipy import linalg as la
from models import Model,states,TIMES
from verify_results11 import raw,deriv
from sampling5 import sample
from stress9 import stress_states
from enrich6 import repeated,compress,SHIFTS
from stable9 import augment_constant
from paper1_core import svd_basis
from maxlift9 import source_actions
from proxy12 import PartialMaxLift
from source12 import plan_edges,CachedSource12
from recover12 import Recovery12,BASE,AUDIT
from recovery8 import mesh8,quadrature_grid
from audit_trajectory10 import eval_trajectory
from run_stage6 import evaluate,TALL,rms,write_csv,timed
from run_lift8 import GT
from bounds9 import bounds,metrics
from shape10 import spot_derivatives
from diag10 import anchors
from max8 import maximum_local_quadrature

def calc_basis(P,x,w,xs):
    ix=list(range(P.d));V,L=raw(P,x,ix);Vs,Ls=raw(P,xs,ix);i=V.shape[1]-2*P.d;nv=i-1
    BX,_=repeated(V[:,:nv],L[:,:nv],w,P.payoff(x),Vs[:,:nv],Ls[:,:nv],P.payoff(xs),tuple(np.r_[SHIFTS,4096.,16384.]),3)
    F,_=source_actions(V[:,:nv],L[:,:nv],w,PartialMaxLift(P,x,0,order=40),Vs[:,:nv],Ls[:,:nv],PartialMaxLift(P,xs,0,order=40))
    C0=compress(V[:,:nv],L[:,:nv],w,36,np.column_stack((BX,F)))
    Ca,_=augment_constant(V[:,:i],L[:,:i],w,C0,P.r)
    B=la.block_diag(Ca,np.eye(2*P.d));C=B@svd_basis(V@B,L@B,w,B.shape[1],.03,1e-12)
    target=np.zeros(V.shape[1]);target[nv]=1.;repair=la.lstsq(C,target,cond=1e-12)[0]
    if np.max(abs(V@C@repair-1))>1e-8:repair=la.lstsq(V@C,np.ones(len(x)),cond=1e-12)[0]
    return V@C,L@C,C,repair

def study(seed,a,out):
    P=Model('F4',8);ix=list(range(8));x,w=sample(P,a.points,seed,'uniform');xs=states(8,128,seed+200000)
    xv=states(8,256,seed+100000);xg=states(8,64,seed+300000);xq=stress_states(P,32,seed+790000)
    xp,_=sample(P,a.guards,seed+400000,'interface-tie');xi,_=sample(P,32,seed+450000,'interface-tie')
    xa,_=sample(P,32,seed+470000,'interface-tie')
    (V,L,C,repair),bt=timed(calc_basis,P,x,w,xs)
    mesh=mesh8('dyadic');(solver),ft=timed(Recovery12,V,L,w,mesh);(v,l),vb=timed(raw,P,xv,ix);phi=v@C;lam=l@C
    (vp,_),gb=timed(raw,P,xp,ix);guard=vp@C
    vq,lq=raw(P,xq,ix);Dv,Hv=deriv(P,xg,ix);Dq,Hq=deriv(P,xq,ix)
    tc=(mesh[:-1,None]+np.diff(mesh)[:,None]*BASE).ravel();ta=(mesh[:-1,None]+np.diff(mesh)[:,None]*AUDIT).ravel()
    tguard=np.r_[tc,ta];qt,qw=quadrature_grid(mesh,3)
    lb=bounds(P,xp,tguard)[0];ts=np.geomspace(3e-6,1,21);nsl=len(mesh)-1
    pred={};ell={};resid={};stress={};greeks={};traj={};rows=[];slabs=[];source=[];direct=[]
    settings=[(0.,True),(.5,True),(.75,True)]
    if seed==42:settings.append((.75,False))
    for theta,defect in settings:
        tag=f't{int(100*theta):02d}'+('' if defect else '_no_defect')
        print('seed',seed,tag,'building source',flush=True)
        mk=lambda y:PartialMaxLift(P,y,theta,a.factors,a.order,defect)
        lift=mk(x);actual=lambda y:PartialMaxLift(P,y,theta,a.factors,a.order,True)
        (edges,plan),pt=timed(plan_edges,mk(xi),a.source_order)
        cache,st=timed(CachedSource12,lift,edges,a.source_order)
        F,prep=timed(solver.prepare,cache)
        # separate time/state audit; actual residual and ablated residual both tracked
        ac=CachedSource12(mk(xa),edges,a.source_order);ab,re,den=ac.audit(ts)
        mm,dd=actual(xa).residual_parts(ts)
        source.extend(dict(seed=seed,tag=tag,tau=t,absolute_rms=b,relative_rms=r,source_rms=d,mismatch_rms=rms(m),defect_rms=rms(e),cache_nodes=cache.npoints) for t,b,r,d,m,e in zip(ts,ab,re,den,mm.T,dd.T))
        (gval),gt=timed(mk(xp).values,tguard)
        b=lb-gval;bc=b[:,:len(tc)].reshape(len(xp),nsl,4).transpose(1,0,2);ba=b[:,len(tc):].reshape(len(xp),nsl,4).transpose(1,0,2)
        (ev,rv),et=timed(actual(xv).fields,TALL);eq=mk(xq).values(TALL);dg=mk(xg).greeks(GT,0);dq=mk(xq).greeks(GT,0)
        ell[tag]=ev;traj[tag+'_edges']=edges
        for mode in ('proxy','free','lower'):
            if not defect and mode=='proxy':continue
            name=tag+'_'+mode;start=time.perf_counter()
            if mode=='proxy':trace=np.zeros((nsl,C.shape[1]));coef=np.zeros((nsl,C.shape[1],6));logs=[]
            else:trace,coef,logs=solver.solve(F,guard,bc,ba,repair,mode=='lower')
            elapsed=time.perf_counter()-start;z,dz=eval_trajectory(mesh,trace,coef,TALL);zg,_=eval_trajectory(mesh,trace,coef,GT)
            (online_pred),ot=timed(lambda:mk(xv).values(TALL)+phi@z)
            pred[name]=online_pred;resid[name]=phi@dz+lam@z+rv;stress[name]=eq+vq@C@z
            for g,(xx,D,H,p0) in [('frozen',(xg,Dv,Hv,dg)),('stress',(xq,Dq,Hq,dq))]:
                d1,h1=spot_derivatives(xx,ix,D@(C@zg),H@(C@zg))
                greeks[g+'_'+name]=p0+np.stack((d1[:,0],h1[:,0]),axis=-1)
            traj[name+'_trace']=trace;traj[name+'_coefficients']=coef
            off=0. if mode=='proxy' else bt+ft+pt+st+prep+elapsed+(gb+gt if mode=='lower' else 0)
            online=ot+(vb if mode!='proxy' else 0)
            if mode=='proxy':online=timed(mk(xv).values,TALL)[1]
            rows.append(dict(seed=seed,method=name,tag=tag,theta=theta,defect=defect,mode=mode,rank=0 if mode=='proxy' else C.shape[1],points=len(x),guards=len(xp) if mode=='lower' else 0,offline_seconds=off,online_seconds=online,total_seconds=off+online,basis_seconds=0 if mode=='proxy' else bt,recovery_seconds=elapsed,source_seconds=0 if mode=='proxy' else pt+st+prep,guard_max=max((r['guard_max'] for r in logs),default=0),audit_max=max((r['audit_max'] for r in logs),default=0)))
            slabs.extend(dict(seed=seed,method=name,**r) for r in logs)
        print(seed,tag,'source seconds',round(pt+st+prep,2),'training total',round(bt+ft,2),flush=True)
    for nz,ny in [(4,24),(6,32),(8,40),(12,48),(16,64),(24,96)]:
        name=f'direct_{nz}_{ny}';p,e=timed(lambda:np.column_stack([maximum_local_quadrature(P,xv,t,nz,ny) for t in TALL]))
        direct.append(dict(seed=seed,method=name,offline_seconds=0.,online_seconds=e,total_seconds=e,factor_order=nz,threshold_order=ny));pred[name]=p
    # Frozen numerical outputs; now access matched historical independent references.
    base=Path('stage11_results/f4');stem=f'F4_d8_{seed}'
    with np.load(base/(stem+'.npz')) as f:
        assert np.array_equal(f['x'],xv) and np.array_equal(f['t'],TALL);Y=f['Y'];U=f['U']
    with np.load(base/('stress_'+stem+'.npz')) as f:
        assert np.array_equal(f['x'],xq);Yq=f['Y'];Uq=f['U']
    gref={}
    for g,xx in [('frozen',xg),('stress',xq)]:
        with np.load(base/(f'greeks_{g}_'+stem+'.npz')) as f:
            assert np.array_equal(f['x'],xx) and np.array_equal(f['t'],GT);gref[g]=(f['Y_a0'],f['U_a0'])
    j=np.searchsorted(TALL,TIMES[1:]);Q,s,_=la.svd(phi,full_matrices=False);Q=Q[:,s>s[0]*1e-11];den=rms(Y[:,j]);grows=[];stressrows=[]
    for r in rows:
        m=r['method'];p=pred[m];e=ell[r['tag']];pr=Q@(Q.T@(Y[:,j]-e[:,j]))
        pe=rms(pr+e[:,j]-Y[:,j])/den;gap=rms(p[:,j]-e[:,j]-pr)/den
        r.update(evaluate(Y,U,p),**metrics(P,xv,TALL,p),projection_rms=pe,recovery_gap=gap,projection_rank=Q.shape[1],residual_rms=rms(resid[m][:,j])/den)
        r['pythagorean_defect']=abs(r['relative_rms']**2-pe**2-gap**2)/max(r['relative_rms']**2,1e-300)
        stressrows.append(dict(seed=seed,method=m,**evaluate(Yq,Uq,stress[m])))
        for g,(y,u) in gref.items():
            gp=greeks[g+'_'+m]
            for k,t in enumerate(GT):
                dd=np.sqrt(np.mean(y[:,k]**2,axis=0));er=np.sqrt(np.mean((gp[:,k]-y[:,k])**2,axis=0));un=np.sqrt(np.mean(u[:,k]**2,axis=0))
                grows.append(dict(seed=seed,method=m,grid=g,tau=t,delta_relative_rms=er[0]/max(dd[0],1e-300),gamma_relative_rms=er[1]/max(dd[1],1e-300),delta_reference_uncertainty=un[0]/max(dd[0],1e-300),gamma_reference_uncertainty=un[1]/max(dd[1],1e-300)))
        print(seed,m,'price %.5g'%r['relative_rms'],'proj %.5g'%pe,'gap %.5g'%gap,'secs %.2f'%r['total_seconds'],flush=True)
    for r in direct:r.update(evaluate(Y,U,pred[r['method']]))
    np.savez_compressed(out/(stem+'.npz'),x=xv,t=TALL,Y=Y,U=U,phi=phi,C=C,mesh=mesh,**pred,**{k+'_ell':v for k,v in ell.items()},**{k+'_residual':v for k,v in resid.items()},**traj)
    np.savez_compressed(out/('stress_'+stem+'.npz'),x=xq,t=TALL,Y=Yq,U=Uq,**stress)
    np.savez_compressed(out/('greeks_'+stem+'.npz'),xf=xg,xq=xq,t=GT,Y_frozen=gref['frozen'][0],U_frozen=gref['frozen'][1],Y_stress=gref['stress'][0],U_stress=gref['stress'][1],**greeks)
    return rows,slabs,source,direct,stressrows,grows
def main():
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,nargs='+',default=[42,142,242]);p.add_argument('--points',type=int,default=1024);p.add_argument('--guards',type=int,default=128);p.add_argument('--factors',type=int,default=4);p.add_argument('--order',type=int,default=40);p.add_argument('--source-order',type=int,default=5);p.add_argument('--output',type=Path,default=Path('stage12_results/f4'));a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True);(a.output/'settings.json').write_text(json.dumps(vars(a),default=str,indent=2));allrows=[[] for _ in range(6)]
    for seed in a.seeds:
        r=study(seed,a,a.output)
        for l,q,name in zip(allrows,r,['records','slabs','source','direct','stress','greeks']):l.extend(q);write_csv(a.output/(name+'.csv'),l)
if __name__=='__main__':main()
