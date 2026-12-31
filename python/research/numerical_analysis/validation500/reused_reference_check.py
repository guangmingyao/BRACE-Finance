"""Reuse identical conditional Gaussian draws across states and times.
The integration formula, scramble seeds, sample counts and control are
the same as collective7. This only avoids recalculating the Gaussian factor
at every time and for each evaluation law.
"""
import argparse,os,sys,time
from pathlib import Path
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import numpy as np
from scipy.special import ndtr
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('repository',type=Path)
p.add_argument('--seed',type=int,default=31021)
p.add_argument('--power',type=int,default=16)
p.add_argument('--records',type=Path,default=Path(__file__).resolve().parent)
a=p.parse_args()
legacy=a.repository.resolve()/'research'/'legacy'
out=a.records.resolve()
sys.path.insert(0,str(legacy))
os.chdir(legacy)
from models import Model,sobol_normal
from collective7 import direction,conditional_collective
def reused(P,x,times,paths,reps,seed):
    k,F=direction(P);S=np.exp(x);w=P.w
    tm=np.asarray(times)
    values=np.empty((reps,len(x),len(tm)))
    for rep in range(reps):
        q=sobol_normal(P.d-1,paths,seed+rep)
        step=q@F.T
        del q
        for j,t in enumerate(tm):
            if t==0: values[rep,:,j]=P.payoff(x);continue
            h=k*np.sqrt(t);eh=np.exp(.5*h*h);disc=np.exp(-P.r*t)
            control=S@(w*np.exp(-P.div*t))
            E=np.exp(t*P.b+np.sqrt(t)*step)
            # Batched state evaluation, same shared residual draws.
            for i in range(0,len(x),32):
                A=(S[i:i+32]*w)@E.T
                z0=np.log(P.strike/A)/h
                val=disc*(eh*A*ndtr(h-z0)-P.strike*ndtr(-z0))
                val-=.5*(disc*eh*A-control[i:i+32,None])
                values[rep,i:i+32,j]=val.mean(1)
            del E
        print('rep',rep+1,'of',reps,flush=True)
    return values.mean(0),values.std(0,ddof=1)/np.sqrt(reps)
def main():
    # Verify the numerical implementation against the original integration
    # routine for a small 100D sample and two independent scrambles.
    P=Model('F3',100); x=np.zeros((4,100));x[:,0]=[-.3,.1,.6,1.]
    tt=[.05,.25,1.]
    y,u=reused(P,x,tt,256,2,12345)
    r,v=zip(*(conditional_collective(P,x,t,256,2,12345) for t in tt))
    np.testing.assert_allclose(y,np.column_stack(r),atol=2e-14,rtol=1e-12)
    np.testing.assert_allclose(u,np.column_stack(v),atol=2e-14,rtol=1e-10)
    print('Equivalence test passed',flush=True)
    P=Model('F3',500); stem=f'F3_d500_{a.seed}'
    f=np.load(out/(stem+'_pred.npz')); x=np.vstack([f['x_fixed'],f['x_narrow']]); tt=f['t']
    start=time.perf_counter()
    Y,U=reused(P,x,tt,2**a.power,8,a.seed+1880000)
    np.savez_compressed(out/(stem+f'_reused_reference_p{a.power}.npz'),t=tt,**{f'{law}_{tag}':arr[i*64:(i+1)*64] for i,law in enumerate(('fixed','narrow')) for tag,arr in [('Y',Y),('U',U)]})
    print('done',time.perf_counter()-start,flush=True)
if __name__=='__main__':main()
