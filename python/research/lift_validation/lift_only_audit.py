"""Recompute the lift-only pricing errors from the original frozen archives.
Usage: python lift_only_audit.py /path/to/BRACE-Finance/python --out output_directory
No fitting, reference integration or tuning; only evaluates the original lift.
"""
import os
for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name]="1"
from pathlib import Path
import argparse,sys,csv
import numpy as np
p=argparse.ArgumentParser(description=__doc__)
p.add_argument("repo",type=Path,nargs="?",default=Path(__file__).resolve().parents[2])
p.add_argument("--out",type=Path,required=True)
p.add_argument("--mat-out",type=Path,help="Optional MATLAB-readable copies of the archived evaluation arrays")
a=p.parse_args()
repo=a.repo.resolve();out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(repo/"research/legacy"))
from models import Model
from run_stage13 import lift_values
cases=[("F1",1),("F2",8),("F2",100),("F3",8),("F3",100),("F3",500),("F4",8),("F4",50),("F4",100),("F5",8)]
mapping={"F1":"F1","F2":"F2","F3":"F3","F4":"F5","F5":"F4"}
records=[]
ablation=[]
methods=("fixed_full","fixed_no5","fixed_shallow","fixed_source","fixed_payoff","fixed_noanchors","fixed_lean")
if a.mat_out:
    from scipy.io import savemat,loadmat
    a.mat_out.mkdir(parents=True,exist_ok=True)
for public,d in cases:
    legacy=mapping[public];P=Model(legacy,d)
    seeds=(31021,31031,31041) if public in ("F1","F2","F3") else (644,744,844)
    for seed in seeds:
        stem=f"{legacy}_d{d}_{seed}"
        if public in ("F1","F2","F3"):
            folder=repo/("research/numerical_analysis/validation500" if d==500 else "research/validation/stage20_results/records")
            pred=folder/(stem+"_pred.npz");ref=folder/(stem+"_reference.npz");method="march60"
        else:
            pred=repo/"research/legacy/stage15_results/primary"/(stem+"_pred.npz")
            ref=repo/"research/legacy/stage14_results/main"/(stem+"_reference.npz")
            method="fixed_full"
        with np.load(pred) as z,np.load(ref) as r:
            t=z["t"];i=np.isin(t,[.01,.05,.25,.5,1.])
            assert i.sum()==5 and np.array_equal(t,r["t"])
            for law in ("fixed","narrow"):
                x=z["x_"+law];Y=r[law+"_Y"][:,i];Yhat=z[law+"__"+method][:,i];U=r[law+"_U"][:,i]
                ell=lift_values(P,x,t[i])
                assert ell.shape==Y.shape and np.isfinite(ell).all()
                rms=lambda v:float(np.sqrt(np.mean(v*v)))
                den=rms(Y)
                assert den>0 and np.isfinite(den)
                if a.mat_out:
                    dest=a.mat_out/f"{public}_d{d}_{seed}_{law}.mat"
                    arrays=dict(x=x,t=t[i][None,:],Y=Y,full=Yhat,U=U,ell=ell)
                    savemat(dest,arrays,do_compression=True)
                    check=loadmat(dest)
                    for key,value in arrays.items(): np.testing.assert_array_equal(check[key],value)
                if public=="F4" and law=="fixed":
                    for variant in methods:
                        e=rms(z[law+"__"+variant][:,i]-Y)/den
                        ablation.append(dict(case=public,legacy_case=legacy,dimension=d,seed=seed,method=variant,relative_rms=e))
                records.append(dict(case=public,legacy_case=legacy,dimension=d,seed=seed,grid="ordinary" if law=="fixed" else "narrow",n_states=len(x),time_points=5,reference_rms=den,lift_abs_rms=rms(ell-Y),lift_relative_rms=rms(ell-Y)/den,brace_abs_rms=rms(Yhat-Y),brace_rel_rms=rms(Yhat-Y)/den,reference_uncertainty=rms(U)/den))
        print(public,d,seed,"verified",flush=True)
with (out/"lift_only_trials.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
summary=[]
for c,d in cases:
    for grid in ("ordinary","narrow"):
        a=[r for r in records if r["case"]==c and r["dimension"]==d and r["grid"]==grid]
        assert len(a)==3
        row=dict(case=c,legacy_case=mapping[c],dimension=d,grid=grid,n_states=a[0]["n_states"],n_seeds=3)
        for metric in ("lift_relative_rms","brace_rel_rms","lift_abs_rms","brace_abs_rms","reference_uncertainty"):
            vals=np.array([r[metric] for r in a])
            row[metric+"_median"]=np.median(vals);row[metric+"_worst"]=max(vals)
        row["ratio_of_medians"]=row["lift_relative_rms_median"]/row["brace_rel_rms_median"]
        summary.append(row)
        if grid=="ordinary":
            print(c,d,*(f"{row[k]:.3e}" for k in ("lift_relative_rms_median","lift_relative_rms_worst","brace_rel_rms_median","brace_rel_rms_worst","ratio_of_medians")))
with (out/"lift_only_summary.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)

with (out/"F4_ablation_trials.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(ablation[0]));w.writeheader();w.writerows(ablation)
ab_summary=[]
for d in (8,50,100):
    for method in methods:
        vals=[r["relative_rms"] for r in ablation if r["dimension"]==d and r["method"]==method]
        assert len(vals)==3
        ab_summary.append(dict(case="F4",legacy_case="F5",dimension=d,method=method,n_seeds=3,median_rms=np.median(vals),worst_rms=max(vals)))
with (out/"F4_ablation_summary.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(ab_summary[0]));w.writeheader();w.writerows(ab_summary)
print(f"Verified {len(records)} lift groups and {len(ablation)} F4 ablation seed/method errors.")
