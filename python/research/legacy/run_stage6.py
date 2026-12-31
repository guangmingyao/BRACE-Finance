"""Stage 6 matched accuracy/cost experiments. All predictions frozen before
independent references are loaded. No reference-derived feature selection."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,csv,json,time,platform
try:
    import resource
except ImportError: # Windows
    resource=None
from pathlib import Path
import numpy as np
import scipy
from scipy import linalg as la
from models import Model,states,CASES,TIMES
from run_stage5 import bank as stage5_bank, TALL, reference
from operator_basis import operator_bank
from baseline import bank as polynomial_bank
from cumulant6 import cumulant_bank
from switch6 import switch_enrichment
from enrich6 import compress,repeated,SHIFTS
from recovery5 import solve
from references import rqmc,maximum_quadrature,geometric_call
from reference_refinement import conditional_rqmc
from run_pilot import rms,fd_1d

def timed(f,*args,**kw):
    s=time.perf_counter();v=f(*args,**kw);return v,time.perf_counter()-s

def write_csv(path,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=keys);wr.writeheader();wr.writerows(rows)

def evaluate(Y,U,pred,phi=None,res=None):
    j=np.searchsorted(TALL,TIMES[1:]);near=np.flatnonzero((TALL>0)&(TALL<=.01))
    den=max(rms(Y[:,j]),1e-300)
    err=rms(pred[:,j]-Y[:,j])/den
    row=dict(relative_rms=err,near_rms=rms(pred[:,near]-Y[:,near])/max(rms(Y[:,near]),1e-300),
         maturity_rms=rms(pred[:,0]-Y[:,0])/max(rms(Y[:,0]),1e-300),max_abs_price_error=float(np.max(np.abs(pred[:,j]-Y[:,j]))),
         reference_uncertainty=rms(U[:,j])/den,negative_fraction=float(np.mean(pred[:,1:]<-1e-10)))
    if phi is not None:
        # Orthogonal sample projection onto numerically resolved singular directions.
        Q,s,_=la.svd(phi,full_matrices=False);keep=s>s[0]*1e-11
        proj=Q[:,keep]@(Q[:,keep].T@Y[:,j])
        e=rms(proj-Y[:,j])/den;gap=rms(pred[:,j]-proj)/den
        row.update(projection_rms=e,recovery_gap=gap,projection_rank=int(keep.sum()),
                   pythagorean_defect=abs(err*err-e*e-gap*gap)/max(err*err,1e-300),
                   residual_rms=rms(res[:,j])/den)
    return row

def make_reference(P,x,seed,args):
    # Refine all F3/F5 validation times at a power independent of competitors.
    path=args.output/f'ref_{P.case}_d{P.d}_{seed}.npz'
    if path.exists():
        with np.load(path) as f:
            if np.array_equal(f['x'],x) and np.array_equal(f['t'],TALL) and int(f['power'])==args.refpower:
                return f['Y'],f['U']
    if P.case in ('F3','F5'):
        vals=[conditional_rqmc(P,x,t,2**args.refpower,8,seed=510001) for t in TALL]
        Y,U=(np.column_stack(v) for v in zip(*vals))
    else:
        Y,U=reference(P,x,seed,args)
    np.savez_compressed(path,x=x,t=TALL,Y=Y,U=U,power=args.refpower)
    return Y,U

def run(P,seed,args):
    print('CASE',P.case,P.d,seed,flush=True)
    (x,xv,w,h,hv),sample_time=timed(lambda:(states(P.d,args.points,seed),states(P.d,args.validation,seed+100000),
        np.ones(args.points),None,None))
    (h,hv),payoff_time=timed(lambda:(P.payoff(x),P.payoff(xv)));sample_time+=payoff_time
    methods=[];shiftsdata=[]
    def banks(make):
        (V,L,_),train=timed(make,P,x)
        (Vv,Lv,_),val=timed(make,P,xv)
        return (V,L,Vv,Lv,train,val)
    def pde(label,data,cap,B=None,shift_time=0.,mesh='uniform',extra=None):
        V,L,Vv,Lv,train,val=data
        C,ct=timed(compress,V,L,w,cap,B)
        (A,D),mt=timed(lambda:(V@C,L@C))
        ((Z,DZ,meta),rt)=timed(solve,A,D,w,h,TALL,6,64 if mesh=='uniform' else 36,1.,None,
                   mesh_kind='power' if mesh=='uniform' else 'dyadic')
        (pred,phi,res),et=timed(lambda:(Vv@C@Z,Vv@C,(Vv@C)@DZ+(Lv@C)@Z))
        offline=sample_time+train+shift_time+ct+mt+rt
        online=val+et
        row=dict(case=P.case,d=P.d,seed=seed,method=label,mesh=mesh,points=len(x),validation=len(xv),
                cap=cap,rank=meta['rank'],raw_bank=V.shape[1],candidates=V.shape[1] if B is None else B.shape[1],
                factorization_count=meta['factorizations'],space_time_unknowns=meta['unknowns'],
                sample_seconds=sample_time,bank_train_seconds=train,shift_seconds=shift_time,
                compression_seconds=ct+mt,recovery_seconds=rt,bank_eval_seconds=val,evaluation_seconds=et,
                offline_seconds=offline,online_seconds=online,total_seconds=offline+online,
                raw_train_bytes=V.nbytes+L.nbytes,raw_validation_bytes=Vv.nbytes+Lv.nbytes)
        if extra:row.update(extra)
        methods.append((row,pred,phi,res))
        print(label,'rank',meta['rank'],'offline',round(offline,3),'online',round(online,3),flush=True)
        return meta['rank']
    base=banks(stage5_bank)
    cap=32 if P.case in ('F1','F2') else 64
    r0=pde('stage5',base,cap)
    if P.case in ('F3','F4','F5'):
        local=banks(lambda P,x:operator_bank(P,x,'union'))
        pde('local_payoff',local,r0)
        del local
        poly=banks(lambda P,x:(*polynomial_bank(P,x),None))
        pde('generic_polynomial',poly,r0)
        del poly
        add=banks(switch_enrichment if P.case=='F4' else cumulant_bank)
        full=tuple(np.column_stack((a,b)) for a,b in zip(base[:4],add[:4]))+(base[4]+add[4],base[5]+add[5])
        if P.case in ('F3','F5'):
            # Fourth-order-only ablation from interleaved k4,k5 columns.
             # Independently time the actual k4 bank for fair cost.
            k4only=banks(lambda P,x:cumulant_bank(P,x,orders=(4,)))
            k4=tuple(np.column_stack((a,b)) for a,b in zip(base[:4],k4only[:4]))+(base[4]+k4only[4],base[5]+k4only[5])
            pde('cumulant4_matched',k4,r0)
            del k4,k4only
        pde('enriched_matched',full,r0)
        pde('enriched_full',full,args.maxrank)
        pde('stage5_full',base,args.maxrank)
        V,L,Vv,Lv=full[:4]
        (B,diag),sr=timed(repeated,V,L,w,h,Vv,Lv,hv,SHIFTS,args.powers)
        shiftsdata.extend(dict(case=P.case,d=P.d,seed=seed,**r) for r in diag)
        # Compare shifted directions only vs hybrid (the latter reweights
        # the full raw bank during compression, not a span expansion of it).
        rs=pde('shifted_only',full,r0,B,sr)
        pde('enriched_shift_rank',full,rs)
        pde('stage5_shift_rank',base,rs)
        (Bbase,_),srb=timed(repeated,*base[:2],w,h,*base[2:4],hv,SHIFTS,args.powers)
        pde('shifted_base',base,r0,Bbase,srb)
        pde('hybrid_matched',full,r0,np.column_stack((np.eye(V.shape[1]),B)),sr)
        pde('hybrid_full',full,args.maxrank,np.column_stack((np.eye(V.shape[1]),B)),sr)
        # First vs repeated powers, same shifts, independently measured action cost.
        (B1,diag1),sr1=timed(repeated,V,L,w,h,Vv,Lv,hv,SHIFTS,1)
        pde('shifted_first_only',full,r0,B1,sr1)
        pde('hybrid_first',full,r0,np.column_stack((np.eye(V.shape[1]),B1)),sr1)
        pde('hybrid_dyadic',full,args.maxrank,np.column_stack((np.eye(V.shape[1]),B)),sr,mesh='dyadic')
    def direct(label,make,**extra):
        pred,et=timed(make)
        methods.append((dict(case=P.case,d=P.d,seed=seed,method=label,mesh='direct',validation=len(xv),
            offline_seconds=0.,online_seconds=et,total_seconds=et,**extra),pred,None,None))
        print(label,'seconds',round(et,3),flush=True)
    if P.case=='F1':
        direct('FD_CN_1D',lambda:fd_1d(P,xv,TALL,801,10000))
    if P.case in ('F1','F2'):
        direct('analytic',lambda:np.column_stack([geometric_call(P,xv,t) for t in TALL]))
    elif not args.no_direct:
        # Single-scramble competitors with independent seeds offset from truth.
        # RQMC uses fixed control variates of existing references, without
        # estimating any coefficient from the reference or validation labels.
        for power in args.direct_powers:
            # rqmc has 2-replicate minimum, count total paths over both.
            direct(f'RQMC_{2**power}x2',lambda power=power:np.column_stack([
                rqmc(P,xv,t,2**power,2,seed+800000)[0] for t in TALL]),paths=2**power,replicates=2)
            if P.case in ('F3','F5'):
                direct(f'conditional_RQMC_{2**power}x2',lambda power=power:np.column_stack([
                    conditional_rqmc(P,xv,t,2**power,2,seed+900000)[0] for t in TALL]),paths=2**power,replicates=2)
        if P.case=='F4':
            for nz,ny in [(8,32),(16,64),(32,96)]:
                direct(f'conditional_GH_GL_{nz}x{ny}',lambda nz=nz,ny=ny:np.column_stack([
                    maximum_quadrature(P,xv,t,nz,ny) for t in TALL]),quadrature_factor=nz,quadrature_threshold=ny)
    # Every method is frozen at this point; comparison truth never used above.
    (Y,U),ref_seconds=timed(make_reference,P,xv,seed,args)
    rows=[];predictions={}
    for row,pred,phi,res in methods:
        row.update(evaluate(Y,U,pred,phi,res),reference_seconds=ref_seconds)
        row['status']='ok' if np.isfinite(pred).all() else 'nonfinite'
        rows.append(row);predictions[row['method']]=pred
        print(row['method'],'RMS',f"{row['relative_rms']:.7g}",'projection',f"{row.get('projection_rms',np.nan):.7g}",flush=True)
    np.savez_compressed(args.output/f'{P.case}_d{P.d}_{seed}.npz',x=xv,t=TALL,Y=Y,U=U,**predictions)
    return rows,shiftsdata

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--cases',nargs='+',choices=CASES,default=['F4','F5'])
    p.add_argument('--seeds',nargs='+',type=int,default=[42,142,242])
    p.add_argument('--dim',type=int,default=8);p.add_argument('--points',type=int,default=4096)
    p.add_argument('--validation',type=int,default=256);p.add_argument('--refpower',type=int,default=16)
    p.add_argument('--maxrank',type=int,default=96);p.add_argument('--powers',type=int,default=3)
    p.add_argument('--direct-powers',nargs='+',type=int,default=[8,10,12])
    p.add_argument('--no-direct',action='store_true')
    p.add_argument('--output',type=Path,default=Path('stage6_results/main'))
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    if a.dim>16:raise ValueError('Stage 6 dense cumulant cap d<=16')
    (a.output/'settings.json').write_text(json.dumps(dict(vars(a),python=platform.python_version(),
          numpy=np.__version__,scipy=scipy.__version__,machine=platform.machine(),threads=1,
          shifts=SHIFTS),default=str,indent=2))
    rows=[];diag=[]
    for c in a.cases:
        for seed in a.seeds:
            r,d=run(Model(c,1 if c=='F1' else a.dim),seed,a)
            rows+=r;diag+=d
            write_csv(a.output/'records.csv',rows);write_csv(a.output/'shift_defects.csv',diag)
    (a.output/'process_resource.json').write_text(json.dumps(dict(peak_process_RSS_KiB=(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024 if platform.system()=='Darwin' else 1) if resource else None)),indent=2))
if __name__=='__main__':main()
