"""Exploratory representation probe, not the final Paper 2 algorithm.
A priori multiscale softplus features use payoff and analytic operator
actions only. Test the original residual solver with this spatial bank.
No tuning on reference prices; no alterations to the frozen benchmarks.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,csv,time
from pathlib import Path
import numpy as np
from scipy.special import ndtr,softmax,logsumexp
from scipy import linalg as la
from models import Model,states,TIMES
from baseline import recover
from paper1_core import svd_basis,shifted
from run_pilot import rms

WIDTHS=(.005,.01,.02,.04,.08,.16,.32)
MAX_TEMPERATURES=(.01,.025,.05,.1)

def geom_quantities(P,x,theta=None):
    """Return g, generator drift B = A g, diffusion Q=grad g^T C grad g."""
    s=np.exp(x)
    if P.case in ('F1','F2'):
        e=np.exp(x@P.w);v=P.w@P.C@P.w
        g=e-P.strike
        B=e*(P.w@P.b+.5*v);Q=e*e*v
    elif P.case in ('F3','F5'):
        weights=P.w if P.case=='F3' else P.signed_w
        a=s*weights
        g=a.sum(axis=1)-P.strike
        B=a@(P.r-P.div)
        Q=np.einsum('ni,ij,nj->n',a,P.C,a)
    else:
        a=softmax(s/theta,axis=1)
        g=theta*logsumexp(s/theta,axis=1)-P.strike
        v=s*a
        Q=np.einsum('ni,ij,nj->n',v,P.C,v)
        B=v@(P.r-P.div)+.5*((a*s*s)@np.diag(P.C)-Q)/theta
    return g,B,Q

def payoff_bank(P,x):
    v=[np.ones(len(x))];l=[P.r*np.ones(len(x))]
    for theta in (MAX_TEMPERATURES if P.case=='F4' else (None,)):
        g,B,Q=geom_quantities(P,x,theta)
        v.append(g);l.append(P.r*g-B)
        for e in WIDTHS:
            z=g/e
            density=np.exp(-z*z/2)/np.sqrt(2*np.pi)
            H=g*ndtr(z)+e*density
            LH=P.r*H-ndtr(z)*B-.5*density/e*Q
            v.append(H);l.append(LH)
    return np.column_stack(v),np.column_stack(l)

def main():
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,default=Path('results/pilot'));p.add_argument('--output',type=Path,default=Path('results/payoff_probe.csv'));p.add_argument('--points',type=int,default=4096);args=p.parse_args()
    rows=[]
    for path in sorted(args.input.glob('*.npz')):
        case,ds,corr,seed=path.stem.split('_')
        d,seed=int(ds[1:]),int(seed)
        if d not in (1,8):continue
        P=Model(case,d,corr);x=states(d,args.points,seed);xv=states(d,256,seed+100000)
        st=time.perf_counter();V,L=payoff_bank(P,x);Vv,Lv=payoff_bank(P,xv)
        setup=time.perf_counter()-st
        initial=P.payoff(x);w=np.ones(len(V));wv=np.ones(len(Vv))
        # The direct payoff space tests approximation independently of shifted enrichment.
        st=time.perf_counter()
        yp,res,phi,meta=recover(P,V,L,Vv,Lv,initial,TIMES,32,6,16)
        direct=dict(method='payoff-space',yp=yp,res=res,phi=phi,meta=meta,seconds=setup+time.perf_counter()-st,shift_defect=np.nan)
        st=time.perf_counter()
        C=svd_basis(V,L,w,V.shape[1],.03,1e-11)
        V0,L0,Vv0,Lv0=(z@C for z in (V,L,Vv,Lv))
        h=initial[:,None]/max(rms(initial),1e-300);hv=P.payoff(xv)[:,None]/max(rms(initial),1e-300)
        B0=la.lstsq(V0,h,cond=1e-12)[0]
        B,_,defect=shifted(V0,L0,w,h,(1.,4.,16.,64.,256.,1024.),4,'power',hv,Vv0,Lv0,wv)
        B=np.column_stack([B0,B])
        yp,res,phi,meta=recover(P,*[z@B for z in (V0,L0,Vv0,Lv0)],initial,TIMES,32,6,16)
        adap=dict(method='payoff-resolvent',yp=yp,res=res,phi=phi,meta=meta,seconds=setup+time.perf_counter()-st,shift_defect=defect)
        # Only now load frozen independent truth, after both fits.
        ref=np.load(path);np.testing.assert_array_equal(xv,ref['x'])
        Y=ref['Y'];den=rms(Y[:,1:])
        for fit in (direct,adap):
            yp=fit['yp'];phi=fit['phi']
            oracle=la.lstsq(phi,Y[:,1:],cond=1e-11)[0]
            row=dict(case=case,d=d,seed=seed,method=fit['method'],rank=fit['meta']['rank'],bank=V.shape[1],points=args.points,relative_rms=rms(yp[:,1:]-Y[:,1:])/den,initial_relative_rms=rms(yp[:,0]-Y[:,0])/max(rms(Y[:,0]),1e-300),sample_projection_oracle=rms(phi@oracle-Y[:,1:])/den,heldout_residual_over_price=rms(fit['res'][:,1:])/den,heldout_shift_defect=fit['shift_defect'],negative_fraction=np.mean(yp[:,1:]< -1e-10),seconds=fit['seconds'])
            rows.append(row)
            print(row,flush=True)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with open(args.output,'w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
if __name__=='__main__':main()
