"""Independent conditional randomized QMC for F3,F5.
Integrate one positively weighted lognormal coordinate analytically,
conditional on all remaining terminal log-prices; no PDE trial functions.
PCA-normal scrambles over the remaining d-1 variables.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,csv
from pathlib import Path
import numpy as np
from scipy.special import ndtr
from models import Model,sobol_normal
from references import geometric_call
from run_pilot import rms

def conditional_call(m,v,K):
    # Underlying positive lognormal with log-mean m, log-variance v.
    mean=np.exp(m+.5*v)
    K=np.broadcast_to(K,mean.shape)
    pos=K>0
    z=(m-np.log(np.maximum(K,1e-300)))/np.sqrt(v)
    return np.where(pos,mean*ndtr(z+np.sqrt(v))-K*ndtr(z),mean-K)

def conditional_rqmc(P,x,t,n=16384,reps=8,seed=188001):
    if t==0:return P.payoff(x),np.zeros(len(x))
    w=P.w if P.case=='F3' else P.signed_w
    i=int(np.argmax(np.where(w>0,w*w*np.diag(P.C),-1.)))
    j=np.delete(np.arange(P.d),i)
    Cj=P.C[np.ix_(j,j)];a=np.linalg.solve(Cj,P.C[j,i])
    cv=t*(P.C[i,i]-P.C[i,j]@a)
    l,Q=np.linalg.eigh(Cj);factor=Q[:,::-1]*np.sqrt(l[::-1])
    disc=np.exp(-P.r*t);samples=[]
    geom=geometric_call(P,x,t) if P.case=='F3' else None
    signed=np.exp(x-t*P.div)@w if P.case=='F5' else None
    for rep in range(reps):
        z=sobol_normal(len(j),n,seed+rep);delta=np.sqrt(t)*(z@factor.T)
        cond=delta@a
        arr=[]
        for k in range(0,len(x),8):
            xx=x[k:k+8]
            other=xx[:,None,j]+t*P.b[j]+delta[None,:,:]
            m=xx[:,i,None]+t*P.b[i]+cond[None,:]
            rest=np.exp(other)@w[j]
            val=conditional_call(m+np.log(w[i]),cv,P.strike-rest)
            if P.case=='F3':
                gmean=other@P.w[j]+P.w[i]*m
                cv_g=P.w[i]**2*cv
                geo=conditional_call(gmean,cv_g,P.strike)
                val=disc*(val-geo)+geom[k:k+len(xx),None]
            else:
                lin=rest+w[i]*np.exp(m+.5*cv)
                val=disc*(val-.5*lin)+.5*signed[k:k+len(xx),None]
            arr.append(val.mean(1))
        samples.append(np.concatenate(arr))
    samples=np.array(samples)
    return samples.mean(0),samples.std(0,ddof=1)/np.sqrt(reps)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input',type=Path,default=Path('results/moments'))
    p.add_argument('--output',type=Path,default=Path('results/reference_refined'))
    p.add_argument('--power',type=int,default=14);p.add_argument('--reps',type=int,default=8)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    rows=[]
    for path in sorted(a.input.glob('*.npz')):
        case,ds,corr,seed=path.stem.split('_')
        P=Model(case,int(ds[1:]),corr)
        with np.load(path) as f:
            x,t,old=f['x'],f['t'],f['Y'];preds={k:f[k] for k in f.files if k not in ('x','t','Y','U')}
        Y=[];U=[]
        for tm in t:
            y,u=conditional_rqmc(P,x,tm,2**a.power,a.reps)
            Y.append(y);U.append(u);print(case,tm,flush=True)
        Y,U=np.column_stack(Y),np.column_stack(U);den=rms(Y[:,1:])
        for k,pred in preds.items():
            rows.append(dict(case=case,d=P.d,method=k,reference_paths=2**a.power,replicates=a.reps,reference_uncertainty=rms(U[:,1:])/den,
                             reference_change=rms(Y[:,1:]-old[:,1:])/den,relative_rms=rms(pred[:,1:]-Y[:,1:])/den))
        np.savez_compressed(a.output/path.name,x=x,t=t,Y=Y,U=U,old_Y=old,**preds)
        with (a.output/'records.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
