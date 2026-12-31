"""Frozen BRACE vs independent total-degree polynomial PDE solver; repeated queries.
One BLAS thread, no reference prices in any fit or hyperparameter selection.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import sys,time,csv,math
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'legacy'))
import numpy as np
from scipy.linalg import lstsq
from compare_stage17 import fixed, aset, raw, states, basis15, raw_labels, FULL, Recovery12, mesh8, source_full, free_trajectory, lift_values, eval_trajectory, sample, Model, conditional_collective, sobol_normal
T=np.array([.01,.05,.25,.5,1.]); SEEDS=(42021,42031,42041)
OUT=ROOT/'results'; OUT.mkdir(exist_ok=True)
def elapsed(fn):
    t=time.perf_counter(); y=fn(); return y,time.perf_counter()-t

def brace_fit(P,seed,mode):
    ix=aset(P); X=fixed(P,seed); V,L=raw(P,X,ix)
    xs=states(P.d,128,seed+1330000); Vs,Ls=raw(P,xs,ix)
    C,_=basis15(P,X,V,L,xs,Vs,Ls,len(ix),raw_labels(P,xs),FULL)
    if mode=='transport':
        Xt=sample(P,256,seed+1335000,'transport')[0]; vt,lt=raw(P,Xt,ix)
        X=np.vstack([X[:768],Xt]); V=np.vstack([V[:768],vt]); L=np.vstack([L[:768],lt])
    mesh=mesh8('dyadic'); sol=Recovery12(V@C,L@C,np.ones(len(X)),mesh,6)
    full,_,_=source_full(P,X,seed,sol)
    force=np.array([sol.Q.T@(sol.sw[:,None]*f) for f in full]); tr,co=free_trajectory(sol,force)
    def predict(x,t):
        v,_=raw(P,x,ix); ell=lift_values(P,x,t); z,_=eval_trajectory(mesh,tr,co,t); return ell+(v@C)@z
    return predict,C.shape[1]

def multiindices(d,p):
    if d==1: return [(k,) for k in range(p+1)]
    return [(k,)+a for k in range(p+1) for a in multiindices(d-1,p-k)]

def moments(m,v,p):
    out=[np.ones_like(m),m]
    for n in range(1,p): out.append((m*out[n]+np.sqrt(n)*(v-1)*out[n-1])/np.sqrt(n+1))
    return np.stack(out[:p+1],axis=-1)

def design(m,v,alpha,p):
    H=moments(m,v,p); D=np.ones((len(m),len(alpha)))
    for i in range(m.shape[1]): D*=H[:,i,alpha[:,i]]
    return D

def poly_fit(P,seed,p):
    lam,Q=np.linalg.eigh(P.C); sig=np.sqrt(np.diag(Q.T@(.04*(np.eye(P.d)+np.ones((P.d,P.d))))@Q)+lam*P.T)
    a=np.array(multiindices(P.d,p)); Z=sobol_normal(P.d,4096,seed+2600000); X=(Z*sig)@Q.T
    A=design(Z,0,a,p); c,_,rank,_=lstsq(A,P.payoff(X),lapack_driver='gelsy',cond=1e-12)
    assert rank==len(a)
    def predict(x,t):
        return np.column_stack([np.exp(-P.r*s)*(design((x+s*P.b)@Q/sig,lam*s/sig**2,a,p)@c) for s in t])
    return predict,rank

def direct(P,x,t,power,seed,reps):
    y,u=zip(*(conditional_collective(P,x,s,2**power,reps,seed+100*i) for i,s in enumerate(t)))
    return np.column_stack(y),np.column_stack(u)

def metrics(y,Y,U,trace,truth):
    rms=lambda z: np.sqrt(np.mean(z*z)); den=rms(Y)
    return dict(rel_rms=rms(y-Y)/den,ref_uncertainty=rms(U)/den,max_abs=np.max(np.abs(y-Y)),trace_rms=rms(trace-truth)/max(rms(truth),1e-300),negative_frac=np.mean(y<-1e-10))

def write_rows(file,rows):
    with open(file,'w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)

def one(P,seed,batches):
    xs=[states(P.d,32 if batches>1 else 64,seed+2700000+100*b) for b in range(batches)]
    arrays={'x':np.stack(xs),'t':T}; methods={}; records=[]
    specs=[('BRACE_fixed',lambda:brace_fit(P,seed,'fixed')),('BRACE_transport',lambda:brace_fit(P,seed,'transport'))]
    if batches==1: specs.extend((f'Hermite_p{p}',lambda p=p:poly_fit(P,seed,p)) for p in (3,4,5))
    for name,fit in specs:
        (fn,rank),offline=elapsed(fit); on=[]; ys=[]; traces=[]
        for x in xs:
            y,s=elapsed(lambda:fn(x,T)); on.append(s);ys.append(y);traces.append(fn(x,[0.])[:,0])
        methods[name]=(offline,on,np.stack(ys),np.stack(traces),rank); print(P.case,P.d,seed,name,round(offline,3),np.round(on,3),flush=True)
    for p in (12,14):
        on=[]; ys=[]
        for b,x in enumerate(xs):
            (y,_),s=elapsed(lambda:direct(P,x,T,p,seed+2800000+1000*b,4)); on.append(s);ys.append(y)
        methods[f'conditional_{p}']=(0.,on,np.stack(ys),np.stack([P.payoff(x) for x in xs]),0); print(P.case,P.d,seed,'conditional',p,np.round(on,3),flush=True)
    # Commit all predictions BEFORE any independent reference queries.
    for name,(off,on,ys,traces,rank) in methods.items(): arrays[name]=ys; arrays[name+'_trace']=traces
    stem=f'{P.case}_d{P.d}_{seed}'; np.savez_compressed(OUT/(stem+'_pred.npz'),**arrays)
    refs=[direct(P,x,T,16 if batches==1 else 15,seed+2900000+1000*b,8) for b,x in enumerate(xs)]
    Y=np.stack([r[0] for r in refs]);U=np.stack([r[1] for r in refs]); truth=np.stack([P.payoff(x) for x in xs]);np.savez_compressed(OUT/(stem+'_ref.npz'),Y=Y,U=U,trace=truth)
    for name,(off,on,ys,traces,rank) in methods.items():
        for b in range(batches):
            n=b+1;records.append(dict(case=P.case,d=P.d,seed=seed,method=name,batches=n,states=sum(len(x) for x in xs[:n]),rank=rank,offline_s=off,batch_s=on[b],online_cumulative_s=sum(on[:n]),total_s=off+sum(on[:n]),**metrics(ys[:n],Y[:n],U[:n],traces[:n],truth[:n])))
    write_rows(OUT/(stem+'.csv'),records)

def check():
    rng=np.random.default_rng(1); m=rng.normal(size=(5,2)); v=np.array([.4,.8]); H=moments(m,v,3)
    np.testing.assert_allclose(H[:,:,2],(m*m+v-1)/np.sqrt(2))
    np.testing.assert_allclose(H[:,:,3],(m**3+3*m*(v-1))/np.sqrt(6))
    a=np.array(multiindices(8,5)); assert len(a)==math.comb(13,5)==1287 and len(np.unique(a,axis=0))==len(a)
    np.testing.assert_allclose(design(m,v,np.array([[1,2]]),3)[:,0],m[:,0]*(m[:,1]**2+v[1]-1)/np.sqrt(2))
    print('Polynomial moment and basis tests passed',flush=True)
if __name__=='__main__':
    check(); np.ones((16,16))@np.ones((16,16));sobol_normal(8,32,123456)
    for case,d,batches in [('F3',8,1),('F5',8,1),('F5',100,3)]:
        for seed in SEEDS:
            if not (OUT/f'{case}_d{d}_{seed}.csv').exists(): one(Model(case,d),seed,batches)
