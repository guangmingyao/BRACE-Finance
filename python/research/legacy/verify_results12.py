"""Independent archive audit: exact inherited references, price/Greek/stress
metrics, projection decomposition, sampled guards, source audit, trace,
finite-quadrature original residual, budget blends and transported moments."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import csv,json
import numpy as np
from scipy import linalg as la
from numpy.testing import assert_allclose
from models import Model,TIMES
from run_stage6 import evaluate,rms,TALL
from run_lift8 import GT
from verify_results11 import raw
from audit_trajectory10 import eval_trajectory
from paper1_core import time_basis
from proxy12 import PartialMaxLift
from source12 import CachedSource12
from sampling5 import sample
from recover12 import BASE,AUDIT
from bounds9 import bounds,metrics
from max8 import maximum_local_quadrature
from estimator12 import TransportMixture,estimate,time_grid
from budget12 import moments,choose

ROOT=Path('stage12_results')
def read(path):return list(csv.DictReader(open(path)))
def same(a,b):assert_allclose(a,b,rtol=3e-9,atol=3e-12)
def check(row,vals):
    for k,v in vals.items():
        if k in row:same(float(row[k]),v)
def tracecheck(mesh,a,c):
    same(a[0],0);T=time_basis(np.array([1.]),c.shape[-1])[0][0];same(a[:-1]+c[:-1]@T,a[1:]);assert np.isfinite(c).all()

def f4():
    P=Model('F4',8);root=ROOT/'f4';rr=read(root/'records.csv');sr=read(root/'stress.csv');gr=read(root/'greeks.csv');dr=read(root/'direct.csv');sl=read(root/'slabs.csv');so=read(root/'source.csv');bs=read(ROOT/'budget/records.csv')
    n=ng=nd=ns=nb=0
    for path in sorted(root.glob('F4_d8_*.npz')):
        seed=int(path.stem.split('_')[-1]);stem=path.stem;f=np.load(path);x=f['x'];Y=f['Y'];U=f['U'];C=f['C'];mesh=f['mesh'];phi=f['phi']
        with np.load(Path('stage11_results/f4')/path.name) as old:
            for k in ('x','t','Y','U'):assert np.array_equal(old[k],f[k])
        V,L=raw(P,x,list(range(8)));same(V@C,phi);lam=L@C
        j=np.searchsorted(TALL,TIMES[1:]);Q,s,_=la.svd(phi,full_matrices=False);Q=Q[:,s>s[0]*1e-11]
        den=rms(Y[:,j]);xp,_=sample(P,128,seed+400000,'interface-tie');A=raw(P,xp,list(range(8)))[0]@C
        xa,_=sample(P,32,seed+470000,'interface-tie');ats=np.geomspace(3e-6,1,21)
        tc=(mesh[:-1,None]+np.diff(mesh)[:,None]*BASE).ravel();ta=(mesh[:-1,None]+np.diff(mesh)[:,None]*AUDIT).ravel();tg=np.r_[tc,ta];lb=bounds(P,xp,tg)[0]
        cache={}
        for r in [v for v in rr if int(v['seed'])==seed]:
            m=r['method'];tag=r['tag'];theta=float(r['theta']);de=r['defect']=='True'
            if tag not in cache:
                lift=PartialMaxLift(P,x,theta,4,40,True);ell,R=lift.fields(TALL);same(ell,f[tag+'_ell'])
                ll=PartialMaxLift(P,xp,theta,4,40,de);bv=lb-ll.values(tg)
                laa=PartialMaxLift(P,xa,theta,4,40,de);ac=CachedSource12(laa,f[tag+'_edges'],5);ab,re,dn=ac.audit(ats)
                mm,dd=PartialMaxLift(P,xa,theta,4,40,True).residual_parts(ats)
                srows=[v for v in so if int(v['seed'])==seed and v['tag']==tag]
                assert len(srows)==len(ats)
                for i,v in enumerate(srows):
                    check(v,dict(tau=ats[i],absolute_rms=ab[i],relative_rms=re[i],source_rms=dn[i],mismatch_rms=rms(mm[:,i]),defect_rms=rms(dd[:,i]),cache_nodes=ac.npoints))
                cache[tag]=(ell,R,bv)
            ell,R,bv=cache[tag];a,c=f[m+'_trace'],f[m+'_coefficients'];tracecheck(mesh,a,c);z,dz=eval_trajectory(mesh,a,c,TALL)
            same(ell+phi@z,f[m]);same(R+phi@dz+lam@z,f[m+'_residual'])
            pr=Q@(Q.T@(Y[:,j]-ell[:,j]));pe=rms(pr+ell[:,j]-Y[:,j])/den;gap=rms(f[m][:,j]-ell[:,j]-pr)/den
            check(r,dict(**evaluate(Y,U,f[m]),**metrics(P,x,TALL,f[m]),projection_rms=pe,recovery_gap=gap,residual_rms=rms(f[m+'_residual'][:,j])/den))
            assert float(r['pythagorean_defect'])<1e-9;n+=1
            if r['mode']!='proxy':
                logs=[v for v in sl if v['method']==m and int(v['seed'])==seed];assert len(logs)==len(mesh)-1
                for k,v in enumerate(logs):
                    T=time_basis(BASE,6)[0];B=time_basis(AUDIT,6)[0];g=np.maximum(bv[:,4*k:4*k+4]-A@(a[k,:,None]+c[k]@T.T),0);ga=np.maximum(bv[:,len(tc)+4*k:len(tc)+4*k+4]-A@(a[k,:,None]+c[k]@B.T),0)
                    check(v,dict(guard_max=g.max(),audit_max=ga.max(),guard_fraction=np.mean(g>1e-7),audit_fraction=np.mean(ga>1e-7)));ns+=1
                    if r['mode']=='lower':assert g.max()<1e-7
            with np.load(root/('stress_'+stem+'.npz')) as q:
                check(next(v for v in sr if v['method']==m and int(v['seed'])==seed),evaluate(q['Y'],q['U'],q[m]))
            with np.load(root/('greeks_'+stem+'.npz')) as g:
                for v in [v for v in gr if v['method']==m and int(v['seed'])==seed]:
                    tagg=v['grid'];i=np.searchsorted(GT,float(v['tau']));y=g['Y_'+tagg][:,i];pred=g[tagg+'_'+m][:,i];u=g['U_'+tagg][:,i]
                    den2=np.maximum(np.sqrt(np.mean(y*y,0)),1e-300);val=np.sqrt(np.mean((y-pred)**2,0))/den2;un=np.sqrt(np.mean(u*u,0))/den2
                    check(v,dict(delta_relative_rms=val[0],gamma_relative_rms=val[1],delta_reference_uncertainty=un[0],gamma_reference_uncertainty=un[1]));ng+=1
        for v in [v for v in dr if int(v['seed'])==seed]:
            nz,ny=int(v['factor_order']),int(v['threshold_order']);p=np.column_stack([maximum_local_quadrature(P,x,t,nz,ny) for t in TALL]);same(p,f[v['method']]);check(v,evaluate(Y,U,p));nd+=1
        with np.load(ROOT/'budget'/path.name) as b:
            # Independently regenerate screening residual/guard score and selection.
            mix=TransportMixture(P,32,seed+550000);xg,_=sample(P,128,seed+570000,'interface-tie');qt,qw=time_grid(mesh,TIMES[1:],3);v,l=raw(P,mix.x,list(range(8)));v=v@C;l=l@C;G=raw(P,xg,list(range(8)))[0]@C;lo=bounds(P,xg,TALL)[0]
            for r in [v0 for v0 in bs if int(v0['seed'])==seed]:
                m=r['method'];tag=m[:3];F=tag+'_free';D=tag+'_lower';alpha=float(r['alpha']);a,c=f[F+'_trace'],f[F+'_coefficients'];h,k=f[D+'_trace']-a,f[D+'_coefficients']-c
                tracecheck(mesh,b[m+'_trace'],b[m+'_coefficients']);same(b[m+'_trace'],a+alpha*h);same(b[m+'_coefficients'],c+alpha*k);same(b[m],f[F]+alpha*(f[D]-f[F]));check(r,evaluate(Y,U,b[m]))
                theta=float(r['theta']);rl=PartialMaxLift(P,mix.x,theta,4,40,True).residual(qt);ell=PartialMaxLift(P,xg,theta,4,40).values(TALL)
                z,dz=eval_trajectory(mesh,a,c,qt);zh,dzh=eval_trajectory(mesh,h,k,qt);R=v@dz+l@z+rl;H=v@dzh+l@zh
                z,_=eval_trajectory(mesh,a,c,TALL);zh,_=eval_trajectory(mesh,h,k,TALL)
                ar,hi,g0,g1,rat=choose(moments(P,mix,qt,qw,R,H),lo-ell-G@z,G@zh)
                check(r,dict(alpha=ar,alpha_max=hi,guard_rms_before=np.sqrt(g0),guard_rms_after=np.sqrt(g1),screen_max_ratio=max(rat)));assert max(rat)<=1.1+1e-8;nb+=1
        f.close()
    print('verified F4',n,'candidates;',ng,'Greek rows;',nd,'direct quadrature rows;',ns,'guard slab rows;',nb,'budget blends')

def estimator(folder):
    settings=json.loads((folder/'settings.json').read_text());rows=read(folder/'records.csv');n=0
    for path in sorted(folder.glob('*.npz')):
        group,tail=path.stem.rsplit('_F',1);case,d,seed,rep=('F'+tail).split('_');d=int(d[1:]);seed=int(seed);rep=int(rep[1:]);P=Model(case,d)
        mix=TransportMixture(P,settings['per_component'],seed+980000+rep*10001+settings['seed_offset'])
        with np.load(path) as f:
            same(f['x'],mix.x);qt=f['qt'];qw=f['qw'];methods=f['methods']
            stem=f'{case}_d{d}_{seed}.npz';p=ROOT/'f4'/stem if group=='new_f4' else Path('stage11_results')/group/stem
            with np.load(p) as data:
                t=data['t'];j=np.searchsorted(t,TIMES[1:]);Y=data['Y'][:,j]
                for m in methods:
                    if m.endswith('_budget'):
                        with np.load(ROOT/'budget'/stem) as b:pred=b[m][:,j]
                    else:pred=data[m][:,j]
                    rs=[r for r in rows if r['group']==group and r['case']==case and int(r['d'])==d and int(r['seed'])==seed and int(r['rep'])==rep and r['method']==m];assert len(rs)==5
                    calc=estimate(P,mix,qt,qw,f[m],TIMES[1:])
                    for i,(r,c) in enumerate(zip(rs,calc)):
                        e=pred[:,i]-Y[:,i];check(r,c);check(r,dict(actual_rms=rms(e),actual_bias=e.mean(),reference_rms=rms(Y[:,i]),effectivity=c['transport_bound']/max(rms(e),1e-300)));n+=1
    assert n==len(rows);print('verified',folder.name,n,'transported/fixed/terminal estimates and actual errors')

def additional():
    from models import states
    from stress9 import stress_states
    P=Model('F4',8);n=nq=nt=0
    fresh=read(ROOT/'fresh/records.csv');stab=read(ROOT/'stabilized/records.csv');nar=read(ROOT/'stabilized/narrow.csv');audit=read(ROOT/'stabilized/transport.csv')
    for seed in (42,142,242):
        stem=f'F4_d8_{seed}.npz';f=np.load(ROOT/'f4'/stem);b=np.load(ROOT/'budget'/stem);ss=np.load(ROOT/'stabilized'/stem)
        x=states(8,512,seed+1120000)
        with np.load(ROOT/'fresh'/stem) as z:
            assert np.array_equal(z['x'],x);same(z['U'],abs(z['Y']-z['Y24']))
            V,L=raw(P,x,list(range(8)));phi=V@f['C']
            for r in [r for r in fresh if int(r['seed'])==seed]:
                m=r['method'];check(r,evaluate(z['Y'],z['U'],z[m]))
                if m.startswith('direct_'):
                    nz,ny=map(int,m.split('_')[1:]);a=np.column_stack([maximum_local_quadrature(P,x[:8],t,nz,ny) for t in TALL]);same(a,z[m][:8])
                else:
                    src=b if m.endswith('_budget') else f;zz,_=eval_trajectory(src['mesh'],src[m+'_trace'],src[m+'_coefficients'],TALL)
                    ell=PartialMaxLift(P,x,int(m[1:3])/100,4,40).values(TALL);same(ell+phi@zz,z[m])
                n+=1
            same(z['Y'][:8],np.column_stack([maximum_local_quadrature(P,x[:8],t,32,96) for t in TALL]))
        for tag in ('frozen','fresh','stress','narrow'):
            path=ROOT/'stabilized'/(stem if tag=='frozen' else tag+'_'+stem)
            with np.load(path) as z:
                x=z['x'];V,L=raw(P,x,list(range(8)));phi=V@ss['C']
                for row in [r for r in stab if int(r['seed'])==seed]:
                    m=row['method'];a,c=ss[m+'_trace'],ss[m+'_coefficients'];tracecheck(ss['mesh'],a,c);zz,_=eval_trajectory(ss['mesh'],a,c,TALL)
                    ell=PartialMaxLift(P,x,int(m[1:3])/100,4,40).values(TALL)
                    same(ell+phi@zz,z[m]);err=evaluate(z['Y'],z['U'],z[m])
                    if tag=='frozen':check(row,err)
                    else:same(float(row[tag+'_relative_rms']),err['relative_rms'])
                    nq+=1
                if tag=='narrow':
                    assert np.array_equal(x,stress_states(P,256,seed+1310000))
                    same(z['Y'][:8],np.column_stack([maximum_local_quadrature(P,x[:8],t,32,96) for t in TALL]))
                    for r in [r for r in nar if int(r['seed'])==seed]:check(r,evaluate(z['Y'],z['U'],z[r['method']]))
        for rep in (0,1):
            mix=TransportMixture(P,128,seed+980000+rep*10001+21001)
            with np.load(ROOT/'stabilized'/f'transport_{seed}_r{rep}.npz') as z:
                same(z['x'],mix.x)
                for m in ('t75_stable_free','t75_stable_lower'):
                    rows=[r for r in audit if int(r['seed'])==seed and int(r['rep'])==rep and r['method']==m];calc=estimate(P,mix,z['qt'],z['qw'],z[m],TIMES[1:])
                    for i,(r,c) in enumerate(zip(rows,calc)):
                        check(r,c);jj=np.searchsorted(TALL,TIMES[i+1]);er=rms(ss[m][:,jj]-ss['Y'][:,jj])
                        check(r,dict(actual_rms=er,effectivity=c['transport_bound']/max(er,1e-300),max_point_residual=np.max(abs(z[m][:,z['qt']<TIMES[i+1]]))));nt+=1
        f.close();b.close();ss.close()
    print('verified',n,'fresh F4 price rows;',nq,'stabilized grid/trajectory checks;',nt,'stabilized transport observations')
if __name__=='__main__':
    f4();estimator(ROOT/'estimator');estimator(ROOT/'estimator_refined');additional()

