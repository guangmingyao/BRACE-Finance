"""Independent transported residual study for all five preserved cases,
F4 new candidates and archived Stage 11 F1--F5 trajectories, through 100D."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,time
from pathlib import Path
import json
import numpy as np
from models import Model,TIMES
from run_stage6 import write_csv,rms
from verify_results11 import raw
from audit_trajectory10 import eval_trajectory
from estimator12 import TransportMixture,estimate,time_grid
from maxlift9 import MaxLift
from lift8 import LocalLift
from proxy12 import PartialMaxLift

def audit_trial(P,seed,group,mesh,methods,Cs,trs,css,lifts,truth,ts,output,n,reps,order,seed_offset=0):
    qt,qw=time_grid(mesh,TIMES[1:],order);j=np.searchsorted(ts,TIMES[1:]);rows=[]
    for rep in range(reps):
        start=time.perf_counter()
        mix=TransportMixture(P,n,seed+980000+rep*10001+seed_offset);x=mix.x
        # fixed raw ordering from source Stage 11 anchored span
        V,L=raw(P,x,list(range(P.d)) if P.d<=8 else sorted(set([0,P.d//2-1,P.d//2,P.d-1])))
        lr={};Rall={}
        for m,C,tr,cs,tag in zip(methods,Cs,trs,css,lifts):
            if tag not in lr:
                if tag=='archive':mk=MaxLift(P,x,40) if P.case=='F4' else LocalLift(P,x)
                else:mk=PartialMaxLift(P,x,int(tag[1:3])/100,4,40,True)
                lr[tag]=mk.fields(qt)[1]
            z,dz=eval_trajectory(mesh,tr,cs,qt);R=V@C@dz+L@C@z+lr[tag]
            Rall[m]=R
            for row in estimate(P,mix,qt,qw,R,TIMES[1:]):rows.append(dict(case=P.case,d=P.d,seed=seed,group=group,method=m,rep=rep,**row))
        np.savez_compressed(output/f'{group}_{P.case}_d{P.d}_{seed}_r{rep}.npz',x=x,qt=qt,qw=qw,methods=np.asarray(methods),**Rall)
        print(group,P.case,P.d,seed,'rep',rep,'done',round(time.perf_counter()-start,2),flush=True)
    # Truth used strictly after residual estimate construction (by lazy loader).
    Y,pred=truth();Y=Y[:,j]
    for row in rows:
        k=np.searchsorted(TIMES[1:],row['tau']);y=Y[:,k];err=pred[row['method']][:,j[k]]-y
        row.update(actual_rms=rms(err),actual_bias=float(np.mean(err)),reference_rms=rms(y),effectivity=row['transport_bound']/max(rms(err),1e-300),
                   fixed_effectivity=row['fixed_bound']/max(rms(err),1e-300),terminal_effectivity=row['terminal_bound']/max(rms(err),1e-300))
    return rows

def main():
    p=argparse.ArgumentParser();p.add_argument('--groups',nargs='+',default=['regression','f5','scale_50','scale_100','f4','new_f4']);p.add_argument('--per-component',type=int,default=32);p.add_argument('--replicates',type=int,default=2);p.add_argument('--order',type=int,default=3);p.add_argument('--output',type=Path,default=Path('stage12_results/estimator'));p.add_argument('--new-methods',nargs='+');p.add_argument('--seed-offset',type=int,default=0);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);(a.output/'settings.json').write_text(json.dumps(vars(a),default=str,indent=2));allrows=[]
    for group in a.groups:
        root=Path('stage12_results/f4') if group=='new_f4' else Path('stage11_results')/group
        if group=='new_f4':
            for path in sorted(root.glob('F4_d8_*.npz')):
                seed=int(path.stem.split('_')[-1]);P=Model('F4',8)
                with np.load(path) as f:
                    methods=[k[:-6] for k in f.files if k.endswith('_trace') and ('_free' in k or '_lower' in k or '_proxy' in k)];mesh=f['mesh'];C=f['C'];trs=[f[m+'_trace'] for m in methods];css=[f[m+'_coefficients'] for m in methods];ts=f['t']
                bp=Path('stage12_results/budget')/path.name
                bm=[]
                if bp.exists():
                    with np.load(bp) as b:
                        bm=[k[:-6] for k in b.files if k.endswith('_trace')]
                        trs.extend(b[m+'_trace'] for m in bm);css.extend(b[m+'_coefficients'] for m in bm)
                    methods.extend(bm)
                if a.new_methods:
                    keep=[i for i,m in enumerate(methods) if m in a.new_methods]
                    methods=[methods[i] for i in keep];trs=[trs[i] for i in keep];css=[css[i] for i in keep];bm=[m for m in bm if m in methods]
                tags=[m.split('_')[0] for m in methods]
                def truth():
                    with np.load(path) as f:
                        Y=f['Y'];pred={m:f[m] for m in methods if m not in bm}
                    if bm:
                        with np.load(bp) as b:pred.update({m:b[m] for m in bm})
                    return Y,pred
                allrows.extend(audit_trial(P,seed,group,mesh,methods,[C]*len(methods),trs,css,tags,truth,ts,a.output,a.per_component,a.replicates,a.order,a.seed_offset))
                write_csv(a.output/'records.csv',allrows)
        else:
            for path in sorted(root.glob('trajectory_*.npz')):
                case,d,seed=path.stem.split('_')[1:];d=int(d[1:]);seed=int(seed);P=Model(case,d);stem=f'{case}_d{d}_{seed}'
                methods=['price_dense','global_screened','stage10_dense']
                with np.load(path) as f:
                    mesh=f['price_dense_mesh'];trs=[f[m+'_trace'] for m in methods];css=[f[m+'_coefficients'] for m in methods]
                with np.load(root/('coeff_'+stem+'.npz')) as f:Cs=[f[m+'_C'] for m in methods];ts=f['t']
                def truth():
                    with np.load(root/(stem+'.npz')) as f:return f['Y'],{m:f[m] for m in methods}
                allrows.extend(audit_trial(P,seed,group,mesh,methods,Cs,trs,css,['archive']*len(methods),truth,ts,a.output,a.per_component,a.replicates,a.order,a.seed_offset))
                write_csv(a.output/'records.csv',allrows)
if __name__=='__main__':main()
