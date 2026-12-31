"""Matched Stage 5 grading/sampling ablations. Stage 4 models/banks fixed.
All reference prices are fetched only after prediction arrays are frozen."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,csv,json,time
from pathlib import Path
import numpy as np
from scipy import linalg as la
from scipy.special import ndtr
from models import Model,states,CASES,TIMES
from operator_basis import operator_bank
from moment_basis import moment_union
from switch_basis import switching_factor
from paper1_core import svd_basis
from sampling5 import sample,domination_constant
from recovery5 import solve
from run_pilot import rms
from references import reference_grid
from reference_refinement import conditional_rqmc

EXTRA=np.array([.0001,.001,.005])
TALL=np.sort(np.r_[TIMES,EXTRA])
CAP={'F1':32,'F2':32,'F3':64,'F4':64,'F5':64}
def bank(P,x):
    if P.case in ('F3','F5'):return moment_union(P,x,'union')
    if P.case=='F4':return switching_factor(P,x)
    return operator_bank(P,x,'union')

def reference(P,x,seed,args):
    archive=Path('stage4_archive')
    folder={'F1':'time64','F2':'time64','F3':'reference_refined','F4':'switch_factor','F5':'reference_refined'}[P.case] if seed==42 else {'F1':'seedcheck','F2':'seedcheck','F3':'moments_seeds','F4':'switch_seeds','F5':'moments_seeds'}[P.case]
    path=archive/folder/f'{P.case}_d{P.d}_{P.correlation}_{seed}.npz'
    work=args.output/f'ref_{P.case}_{P.d}_{seed}.npz'
    if work.exists():
        with np.load(work) as f:
            if np.array_equal(f['x'],x):return f['Y'],f['U']
    Y=np.zeros((len(x),len(TALL)));U=Y.copy()
    if path.exists():
        with np.load(path) as f:
            if np.array_equal(f['x'],x) and np.array_equal(f['t'],TIMES):
                j=np.searchsorted(TALL,TIMES);Y[:,j]=f['Y'];U[:,j]=f['U'];need=EXTRA
            else:need=TALL
    else:need=TALL
    for t in need:
        print('reference',P.case,seed,t,flush=True)
        j=np.searchsorted(TALL,t)
        if P.case in ('F3','F5'): y,u=conditional_rqmc(P,x,t,2**args.refpower,8,seed=510001)
        else: y,u,_=reference_grid(P,x,[t],2**args.refpower,8,510001);y=y[:,0];u=u[:,0]
        Y[:,j]=y;U[:,j]=u
    np.savez_compressed(work,x=x,Y=Y,U=U,t=TALL)
    return Y,U

def metrics(P,x,Y,U,pred,res,phi,setup,elapsed,meta,seed,label,kind,beta,slabs,points,w):
    j=np.searchsorted(TALL,TIMES[1:]);near=np.flatnonzero((TALL>0)&(TALL<=.01))
    den=max(rms(Y[:,j]),1e-300);dennear=max(rms(Y[:,near]),1e-300)
    oracle=la.lstsq(phi,Y[:,j],cond=1e-11)[0];proj=phi@oracle
    kink=abs(P.intrinsic(x))<.03
    return dict(case=P.case,d=P.d,seed=seed,label=label,sampler=kind,beta=beta,slabs=slabs,points=points,
        rank=meta['rank'],factorizations=meta['factorizations'],relative_rms=rms(pred[:,j]-Y[:,j])/den,
        projection_rms=rms(proj-Y[:,j])/den,near_maturity_rms=rms(pred[:,near]-Y[:,near])/dennear,
        near_kink_rms=rms((pred[:,near]-Y[:,near])[kink])/max(rms(Y[:,near][kink]),1e-300) if kink.any() else np.nan,
        maturity_rms=rms(pred[:,0]-Y[:,0])/max(rms(Y[:,0]),1e-300),
        residual=rms(res[:,j])/den,near_residual=rms(res[:,near])/dennear,
        negative_fraction=np.mean(pred[:,1:]<-1e-10),min_normalized=pred[:,1:].min()/den,
        reference_uncertainty=rms(U[:,j])/den,near_reference_uncertainty=rms(U[:,near])/dennear,
        sampled_constraint_violation=meta['sampled_constraint_violation'],active_iterations=meta['active_iterations'],
        weights_mean=np.mean(w),effective_sample_fraction=np.mean(w)**2/np.mean(w*w),
        setup_seconds=setup,recovery_seconds=elapsed,total_seconds=setup+elapsed)

def run(P,seed,args):
    cap=CAP[P.case];xv=states(P.d,args.validation,seed+100000)
    # independent constraints; never use validation states for recovery.
    xp=states(P.d,args.positive_points,seed+765432)
    Vv,Lv,_=bank(P,xv)
    # finite differences only for the two analytical price cases.
    greek=P.case in ('F1','F2')
    if greek:
        hv=.0002;dx=np.zeros(P.d);dx[0]=hv
        Vplus=bank(P,xv+dx)[0];Vminus=bank(P,xv-dx)[0]
    rows=[];preds={};objs=[];baseC=None
    kinds=['uniform','interface'] if P.case!='F4' else ['uniform','interface-tie']
    if args.only_uniform or args.positive_only or args.dyadic_only:kinds=kinds[:1]
    if args.transport_only:kinds=['transport']
    for kind in kinds:
        st=time.perf_counter();x,w=sample(P,args.points,seed,kind);V,L,_=bank(P,x)
        C=svd_basis(V,L,w,cap,.03,1e-10)
        if kind=='uniform':baseC=C.copy()
        setup=time.perf_counter()-st
        if kind=='uniform':
            configs=[('uniform64',1.,64,False,C),('graded32',2.,32,False,C),('graded64',2.,64,False,C)]
            if args.short:configs=[configs[0],configs[2]]
            if args.positive_only:configs=[configs[0]]
            if args.dyadic:configs.append(('dyadic36',1.,36,False,C))
            if args.dyadic_only:configs=[configs[0],('dyadic36',1.,36,False,C)]
        elif kind=='transport':configs=[('transport64',1.,64,False,C),('transport_dyadic36',1.,36,False,C)]
        else:configs=[('interface64',1.,64,False,C),('interface_graded64',2.,64,False,C),('interface_fixed64',1.,64,False,baseC)]
        if (args.positive or args.positive_only) and kind=='uniform':
            configs.append(('positive64',1.,64,True,C))
        for label,beta,slabs,pos,transform in configs:
            A,B,VV,LL=[f@transform for f in (V,L,Vv,Lv)]
            constraint=bank(P,xp)[0]@transform if pos else None
            st=time.perf_counter();Z,DZ,meta=solve(A,B,w,P.payoff(x),TALL,6,slabs,beta,constraint,mesh_kind='dyadic' if 'dyadic36' in label else 'power',repair=not args.no_repair)
            elapsed=time.perf_counter()-st
            pred=VV@Z;res=VV@DZ+LL@Z
            # Independent empirical graph Gram relative to training, same space.
            GT=(A.T@(w[:,None]*A)+.03**2*B.T@(w[:,None]*B))/len(w)
            GV=(VV.T@VV+.03**2*LL.T@LL)/len(VV)
            e=la.eigvalsh(GT);floor=max(e[-1]*1e-12,1e-300)
            ev=la.eigvalsh(GV,GT+floor*np.eye(len(GT)))
            meta.update(gram_min=float(ev[0]),gram_max=float(ev[-1]))
            if greek:
                plus=Vplus@transform@Z;minus=Vminus@transform@Z
                meta['delta']=(plus-minus)/(2*hv)/np.exp(xv[:,0,None])
                meta['gamma']=((plus+minus-2*pred)/hv**2-(plus-minus)/(2*hv))/np.exp(2*xv[:,0,None])
            objs.append((label,kind,beta,slabs,pred,res,VV,setup,elapsed,meta,w))
            preds[label]=pred
            print(P.case,seed,label,'recovered in',round(elapsed,3),'s; constraint violation',meta['sampled_constraint_violation'],flush=True)
    Y,U=reference(P,xv,seed,args)
    for label,kind,beta,slabs,pred,res,VV,setup,elapsed,meta,w in objs:
        row=metrics(P,xv,Y,U,pred,res,VV,setup,elapsed,meta,seed,label,kind,beta,slabs,args.points,w)
        row.update(domination_constant=domination_constant(P),gram_min=meta['gram_min'],gram_max=meta['gram_max'],repair_total=meta['repair_total'],raw_constraint_violation=meta['raw_constraint_violation'])
        if greek:
            t=TALL[1:];m=xv@P.w;mu=m[:,None]+t*(P.w@P.b);v=t*(P.w@P.C@P.w)
            s=np.sqrt(v);d1=(mu-np.log(P.strike)+v)/s
            D=np.exp(mu+.5*v-P.r*t)*ndtr(d1);G=D+np.exp(mu+.5*v-P.r*t-d1*d1/2)/np.sqrt(2*np.pi)/s
            delta=P.w[0]*D/np.exp(xv[:,0,None]);gamma=(P.w[0]**2*G-P.w[0]*D)/np.exp(2*xv[:,0,None])
            j=np.searchsorted(TALL[1:],TIMES[1:])
            row.update(delta_rms=rms(meta['delta'][:,1:][:,j]-delta[:,j])/rms(delta[:,j]),gamma_rms=rms(meta['gamma'][:,1:][:,j]-gamma[:,j])/rms(gamma[:,j]))
            near=np.flatnonzero(t<=.01)
            row.update(near_delta_rms=rms(meta['delta'][:,1:][:,near]-delta[:,near])/rms(delta[:,near]),near_gamma_rms=rms(meta['gamma'][:,1:][:,near]-gamma[:,near])/rms(gamma[:,near]))
        else:row.update(delta_rms=np.nan,gamma_rms=np.nan,near_delta_rms=np.nan,near_gamma_rms=np.nan)
        row['status']='ok' if np.isfinite(pred).all() and row['relative_rms']<1 and row['sampled_constraint_violation']<1e-7 else 'diagnostic_failure'
        rows.append(row);print(P.case,seed,label,'error',row['relative_rms'],'near',row['near_maturity_rms'],'negative',row['negative_fraction'],flush=True)
    np.savez_compressed(args.output/f'{P.case}_{P.d}_{seed}.npz',x=xv,t=TALL,Y=Y,U=U,**preds)
    return rows

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--cases',nargs='+',choices=CASES,default=list(CASES));p.add_argument('--seeds',nargs='+',type=int,default=[42])
    p.add_argument('--dim',type=int,default=8);p.add_argument('--points',type=int,default=4096);p.add_argument('--validation',type=int,default=256)
    p.add_argument('--refpower',type=int,default=13);p.add_argument('--positive-points',type=int,default=64)
    p.add_argument('--positive',action='store_true');p.add_argument('--positive-only',action='store_true');p.add_argument('--no-repair',action='store_true');p.add_argument('--dyadic',action='store_true');p.add_argument('--dyadic-only',action='store_true');p.add_argument('--transport-only',action='store_true');p.add_argument('--short',action='store_true');p.add_argument('--only-uniform',action='store_true')
    p.add_argument('--output',type=Path,default=Path('results/main'));a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    (a.output/'settings.json').write_text(json.dumps(vars(a),default=str,indent=2))
    rows=[]
    for c in a.cases:
        for seed in a.seeds:
            rows+=run(Model(c,1 if c=='F1' else a.dim),seed,a)
            with (a.output/'records.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
