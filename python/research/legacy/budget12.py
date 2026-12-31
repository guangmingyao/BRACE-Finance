"""Global continuous-trajectory blend chosen without reference prices.
Constrain numerical transported residual estimates on each primary time,
minimize known lower-bound violations on a disjoint guard set.
No hard feasibility guarantee; independent audit uses other scrambles."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import csv,time
import numpy as np
from scipy.optimize import minimize_scalar
from models import Model,TIMES
from estimator12 import TransportMixture,time_grid
from sampling5 import sample
from verify_results11 import raw
from audit_trajectory10 import eval_trajectory
from run_stage6 import TALL,evaluate,write_csv,rms
from proxy12 import PartialMaxLift
from bounds9 import bounds,metrics

def moments(P,mix,qt,qw,R,H):
    a=[]
    for t in TIMES[1:]:
        k=qt<t;v=t-qt[k];w=mix.weights(v);A=R[:,k];B=H[:,k];wt=qw[k]*np.exp(-P.r*v)
        a.append((np.mean(w*A*A,axis=0),np.mean(w*A*B,axis=0),np.mean(w*B*B,axis=0),wt))
    return a
def scores(m,alpha):
    return np.array([np.sqrt(np.maximum(a+2*alpha*b+alpha*alpha*c,0))@w for a,b,c,w in m])
def choose(m,g,h,cap=1.1):
    base=scores(m,0);limit=cap*base+1e-14
    if np.all(scores(m,1)<=limit):hi=1.
    else:
        lo=0.;hi=1.
        for _ in range(50):
            mid=(lo+hi)/2
            if np.all(scores(m,mid)<=limit):lo=mid
            else:hi=mid
        hi=lo
    def loss(a):return float(np.mean(np.maximum(g-a*h,0)**2))
    candidates=[0.,hi]
    if hi>1e-14:candidates.append(minimize_scalar(loss,bounds=(0.,hi),method='bounded',options={'xatol':1e-12}).x)
    alpha=min(candidates,key=loss)
    return alpha,hi,loss(0),loss(alpha),scores(m,alpha)/np.maximum(base,1e-300)

def main():
    P=Model('F4',8);root=Path('stage12_results/f4');out=Path('stage12_results/budget');out.mkdir(exist_ok=True)
    rr=list(csv.DictReader(open(root/'records.csv')));rows=[]
    for path in sorted(root.glob('F4_d8_*.npz')):
        seed=int(path.stem.split('_')[-1]);stem=path.stem
        f=np.load(path);C=f['C'];mesh=f['mesh'];xv=f['x'];qt,qw=time_grid(mesh,TIMES[1:],3)
        start=time.perf_counter();mix=TransportMixture(P,32,seed+550000);xg,_=sample(P,128,seed+570000,'interface-tie')
        V,L=raw(P,mix.x,list(range(8)));V=V@C;L=L@C
        G,_=raw(P,xg,list(range(8)));G=G@C;lo=bounds(P,xg,TALL)[0];common=time.perf_counter()-start
        record=dict(mesh=mesh,C=C,x=xv,t=TALL)
        for tag in ('t00','t50','t75'):
            start=time.perf_counter();theta=int(tag[1:])/100;F=tag+'_free';D=tag+'_lower';m=tag+'_budget'
            ell=PartialMaxLift(P,xg,theta,4,40).values(TALL);rl=PartialMaxLift(P,mix.x,theta,4,40).residual(qt)
            a,b=f[F+'_trace'],f[D+'_trace'];c,d=f[F+'_coefficients'],f[D+'_coefficients']
            z,dz=eval_trajectory(mesh,a,c,qt);zh,dzh=eval_trajectory(mesh,b-a,d-c,qt)
            R=V@dz+L@z+rl;H=V@dzh+L@zh
            z,_=eval_trajectory(mesh,a,c,TALL);zh,_=eval_trajectory(mesh,b-a,d-c,TALL)
            g=lo-ell-G@z;h=G@zh;mom=moments(P,mix,qt,qw,R,H);alpha,amax,g0,g1,rat=choose(mom,g,h)
            sec=common+time.perf_counter()-start
            record[m+'_trace']=a+alpha*(b-a);record[m+'_coefficients']=c+alpha*(d-c);record[m]=f[F]+alpha*(f[D]-f[F]);record[m+'_alpha']=alpha
            fr,lr=[next(i for i in rr if int(i['seed'])==seed and i['method']==name) for name in [F,D]]
            # conservative full costs of both candidates; online once.
            off=float(fr['offline_seconds'])+float(lr['offline_seconds'])+sec;on=float(fr['online_seconds'])
            rows.append(dict(seed=seed,method=m,theta=theta,alpha=alpha,alpha_max=amax,guard_rms_before=np.sqrt(g0),guard_rms_after=np.sqrt(g1),screen_max_ratio=max(rat),selection_seconds=sec,offline_seconds=off,online_seconds=on,total_seconds=off+on,
                             **{f'screen_ratio_t{k}':v for k,v in enumerate(rat)}))
            print(seed,m,'alpha',alpha,'guard',np.sqrt(g0),np.sqrt(g1),'ratio',max(rat),flush=True)
        # Reference read after selection; stress and Greek predictions are affine.
        Y,U=f['Y'],f['U'];record['Y']=Y;record['U']=U
        with np.load(root/('stress_'+stem+'.npz')) as sq:
            for r in rows[-3:]:
                m=r['method'];tag=m[:3];a=r['alpha'];p=record[m]
                r.update(evaluate(Y,U,p),**metrics(P,xv,TALL,p))
                r['stress_relative_rms']=evaluate(sq['Y'],sq['U'],sq[tag+'_free']+a*(sq[tag+'_lower']-sq[tag+'_free']))['relative_rms']
                print(seed,m,'price',r['relative_rms'],flush=True)
        np.savez_compressed(out/(stem+'.npz'),**record);f.close();write_csv(out/'records.csv',rows)
if __name__=='__main__':main()
