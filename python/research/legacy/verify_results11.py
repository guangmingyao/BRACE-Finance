"""Independently recompute Stage 11 archived prices, shape and Greek metrics,
projection identities, exact residual Gram screens, continuous traces,
and local sampled projected-residual budgets where compact QR audit data
are saved. No output-reference price enters the screening algorithm.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import json,argparse
from types import SimpleNamespace
import numpy as np
from scipy import linalg as la
from scipy.special import roots_legendre
from numpy.testing import assert_allclose
from models import Model,TIMES,states
from blend10 import read,load,raw_values
from run_stage7 import bank
from layer8 import short_features
from diag10 import raw_diag,anchors
from shape10 import shape_metrics,spot_derivatives,lift_greeks
from lift8 import LocalLift
from maxlift9 import MaxLift
from run_stage6 import evaluate,TALL,rms
from bounds9 import metrics
from sampling5 import sample
from recovery8 import quadrature_grid
from recover11 import flat
from paper1_core import time_basis
from audit_trajectory10 import eval_trajectory
from mix11 import normalized_gaps,coverage_gaps,select11,shape_objective,shape_gaps,residual_gram
from cost11 import frontier
ROOT=Path('stage11_results')
GROUPS=['f5','f4','regression','scale_50','scale_100','continuous_audit']
GLOBALS=('global_screened','global_coverage')
CFG=SimpleNamespace(switch_pool='dual',switch_order=32,switch_factors=8)
def check(a,b,label,atol=3e-13,rtol=3e-9):
    assert_allclose(float(a),float(b),rtol=rtol,atol=atol,err_msg=label)
def raw(P,x,ix):
    V,L,_=bank(P,x,CFG);U,M,_=short_features(P,x);a,b,_,_=anchors(P,x,ix)
    return np.column_stack((V,U,np.ones(len(x)),a)),np.column_stack((L,M,np.full(len(x),P.r),b))
def deriv(P,x,ix):
    _,d,h=raw_diag(P,x,ix);_,_,ad,ah=anchors(P,x,ix)
    return np.concatenate((d,ad),axis=-1),np.concatenate((h,ah),axis=-1)
def verify_local(tr,m,logs):
    mesh=tr[m+'_mesh'];a=tr[m+'_trace'];c=tr[m+'_coefficients']
    key=m+'_price_continuations'
    if key not in tr:return 0
    cp=tr[key];A=tr['price_dense_qr_value'];B=tr['price_dense_qr_operator'];F=tr['price_dense_qr_forcing']
    z,w=roots_legendre(14);q=(z+1)/2;w=w/2;T,D=time_basis(q,6)
    for i,(l,h) in enumerate(zip(mesh[:-1],mesh[1:])):
        dt=h-l;M=np.kron(np.sqrt(w[:,None])*D/dt,A)+np.kron(np.sqrt(w[:,None])*T,B)
        rhs=(np.sqrt(w[:,None])*(F[i]-B@a[i,:,None]).T).ravel()
        rp=la.norm(M@flat(cp[i])-rhs);rv=la.norm(M@flat(c[i])-rhs);row=logs[i]
        check(rp,row['local_price_residual'],'local baseline',atol=1e-10)
        check(rv,row['local_residual'],'local residual',atol=1e-10)
        cap=(1+float(row['local_budget']))*rp+1e-14
        check(cap,row['local_cap'],'local cap',atol=1e-10);assert rv<=cap+1e-10*max(1.,cap)
    return len(mesh)-1
def main():
    p=argparse.ArgumentParser();p.add_argument('--groups',nargs='+',default=GROUPS);p.add_argument('--skip-cost',action='store_true');a=p.parse_args()
    n=ng=ns=nt=nloc=ngram=0;maxtrace=0.;cases=set();base_diff=[]
    for group in a.groups:
        folder=ROOT/group;rows=read(folder/'records.csv');slabs=read(folder/'slabs.csv');cfg=json.loads((folder/'settings.json').read_text())
        keys=list(dict.fromkeys((r['case'],r['d'],r['seed']) for r in rows))
        for case,d,seed in keys:
            P=Model(case,int(d));s=int(seed);stem=f'{case}_d{d}_{seed}';cases.add(case)
            f=load(folder/(stem+'.npz'));sh=load(folder/('shape_'+stem+'.npz'));co=load(folder/('coeff_'+stem+'.npz'));tr=load(folder/('trajectory_'+stem+'.npz'));sc=load(folder/('screen_'+stem+'.npz'))
            x,t,Y,U,ell=(f[k] for k in ('x','t','Y','U','ell'));assert np.array_equal(t,TALL)
            ix=co['assets'].tolist();C=co['price_dense_C'];V,L=raw(P,x,ix);phi=V@C;Q,sig,_=la.svd(phi,full_matrices=False);Q=Q[:,sig>sig[0]*1e-11]
            j=np.searchsorted(t,TIMES[1:]);den=rms(Y[:,j]);proj=Q@(Q.T@(Y[:,j]-ell[:,j]));pe=rms(proj+ell[:,j]-Y[:,j])/den
            rr=[r for r in rows if (r['case'],r['d'],r['seed'])==(case,d,seed)];assert len(rr)==8
            assert_allclose(Y[:,0],P.payoff(x),atol=1e-13)
            mesh=tr['price_dense_mesh'];qt,qw=quadrature_grid(mesh,7)
            xs=states(P.d,128,s+200000);xt,_=sample(P,128,s+210000,'transport');xh,_=sample(P,128,s+440000,'interface-tie' if case=='F4' else 'interface')
            Vs,Ls=raw(P,xs,ix);Vt,Lt=raw(P,xt,ix);mk=lambda y:MaxLift(P,y,cfg['max_order']) if case=='F4' else LocalLift(P,y)
            rs=mk(xs).fields(qt)[1];rt=mk(xt).fields(qt)[1];ed,eg=lift_greeks(mk(xh),TALL,ix);D,H=deriv(P,xh,ix);D=D@C;H=H@C
            R1=[];R2=[];G=[];methods=sc['methods'].tolist()
            for m in methods:
                z,dz=eval_trajectory(mesh,tr[m+'_trace'],tr[m+'_coefficients'],qt)
                rm=Vs@C@dz+Ls@C@z+rs;ru=Vt@C@dz+Lt@C@z+rt
                R1.append((rm*np.sqrt(qw[None,:]/len(xs))).ravel());R2.append((ru*np.sqrt(qw[None,:]/len(xt))).ravel())
                z=co[m+'_Z'];dd,gg=spot_derivatives(xh,ix,D@z,H@z);G.append(shape_gaps(P,xh,TALL,ix,dd+ed,gg+eg))
            gram=np.array([residual_gram(R1),residual_gram(R2)]);assert_allclose(gram,sc['grams'],rtol=2e-8,atol=1e-13)
            G=np.array(G);assert_allclose(G,sc['raw_gaps'],rtol=2e-8,atol=3e-10)
            GG,ss=normalized_gaps(G);GC,cs,cw=coverage_gaps(G,ss)
            assert_allclose(GG,sc['normalized_gaps'],rtol=2e-7,atol=1e-6);assert_allclose(GC,sc['coverage_gaps'],rtol=2e-7,atol=1e-6)
            for m,ww,GG0 in zip(GLOBALS,(sc['weights'],sc['coverage_weights']),(GG,GC)):
                row=next(r for r in rr if r['method']==m);assert_allclose(ww.sum(),1.,atol=1e-12);assert np.min(ww)>=-1e-12
                norm=np.sqrt(np.maximum(np.einsum('i,gij,j->g',ww,gram,ww),0))
                ratios=norm/np.sqrt(gram[:,0,0]);assert ratios.max()<=1.1+2e-8
                check(ratios[0],row['mu_ratio'],'mu screen');check(ratios[1],row['transport_ratio'],'transport screen')
                ri=shape_objective(GG0,np.eye(len(ww))[0])[0];rf=shape_objective(GG0,ww)[0]
                check(ri,row['screen_initial'],'initial shape screen',rtol=2e-7);check(rf,row['screen_final'],'final shape screen',rtol=2e-7);assert rf<=ri+1e-10
                # Selection outcome reproduced from archived inputs; optimizer
                # weights can be nonunique, compare objective and feasibility.
                w2,_=select11(sc['grams'],sc['normalized_gaps'] if m==GLOBALS[0] else sc['coverage_gaps'],cfg['global_budget'])
                check(shape_objective(GG0,w2)[0],rf,'screen reproducibility',rtol=2e-6,atol=1e-8)
                assert_allclose(co[m+'_Z'],sum(ww[k]*co[q+'_Z'] for k,q in enumerate(methods)),atol=1e-12)
                assert_allclose(tr[m+'_trace'],sum(ww[k]*tr[q+'_trace'] for k,q in enumerate(methods)),atol=1e-12)
                assert_allclose(tr[m+'_coefficients'],sum(ww[k]*tr[q+'_coefficients'] for k,q in enumerate(methods)),atol=1e-12)
                ngram+=1
            for r in rr:
                m=r['method'];p0=f[m];dd,gg=sh[m+'_delta'],sh[m+'_gamma']
                assert np.isfinite(p0).all() and np.isfinite(dd).all() and np.isfinite(gg).all()
                assert_allclose(p0[:,0],P.payoff(x),atol=1e-13);assert_allclose(co[m+'_C'],C,atol=1e-13)
                for k,v in dict(evaluate(Y,U,p0),**metrics(P,x,t,p0),**shape_metrics(P,x,t,sh['assets'],dd,gg)).items():check(v,r[k],group+'/'+m+'/'+k)
                z,dd0=eval_trajectory(mesh,tr[m+'_trace'],tr[m+'_coefficients'],t);assert_allclose(z,co[m+'_Z'],atol=2e-11);assert_allclose(phi@z+ell,p0,atol=2e-12)
                tv,_=time_basis(np.array([1.]),6);a0=tr[m+'_trace'];c=tr[m+'_coefficients'];end=a0+np.einsum('srp,p->sr',c,tv[0])
                defect=float(np.max(abs(end[:-1]-a0[1:])));maxtrace=max(maxtrace,defect);assert defect<1e-11;assert_allclose(a0[0],0,atol=1e-12)
                gap=rms(p0[:,j]-ell[:,j]-proj)/den;check(pe,r['projection_rms'],'projection');check(gap,r['recovery_gap'],'recovery gap')
                err=float(r['relative_rms']);assert abs(err*err-pe*pe-gap*gap)/max(err*err,1e-300)<1e-5
                if r.get('fine_audit_rms'):
                    fine=load(Path('stage7_results/audit100')/f'F5_d{d}_equicorrelation_{seed}.npz')
                    assert np.array_equal(x,fine['x']);jj=np.searchsorted(t,fine['t'])
                    check(rms(p0[:,jj]-fine['Y'])/rms(fine['Y']),r['fine_audit_rms'],'fine independent price audit')
                    check(rms(fine['U'])/rms(fine['Y']),r['fine_reference_uncertainty'],'fine independent uncertainty')
                z,dz=eval_trajectory(mesh,a0,c,qt)
                r1=float(np.sqrt(np.mean(((Vs@C@dz+Ls@C@z+rs)**2)@qw)));r2=float(np.sqrt(np.mean(((Vt@C@dz+Lt@C@z+rt)**2)@qw)))
                check(r1,r['independent_residual_score'],'mu residual',atol=1e-10);check(r2,r['transport_residual_score'],'transport residual',atol=1e-10)
                logs=[b for b in slabs if all(b[k]==r[k] for k in ('case','d','seed','method'))];assert len(logs)==60
                assert all(float(b['enforced_max_0'])<=1e-9 for b in logs)
                check(max(float(b['enforced_max_0']) for b in logs),r['guard_max_price'],'price guard log')
                if r.get('local_budget'):
                    assert all(float(b['local_residual'])<=float(b['local_cap'])+1e-10*max(1.,float(b['local_cap'])) for b in logs)
                    assert all(float(b['shape_final_score'])<=float(b['shape_initial_score'])+1e-10 for b in logs)
                    nloc+=verify_local(tr,m,logs)
                nt+=60;n+=1
            # Baseline comparison at same x and reference, not conflating seeds.
            oldgrp='scale_50' if group=='scale_50' else 'scale_100' if group=='scale_100' else 'f4' if case=='F4' else 'f5' if case=='F5' else 'regression'
            old=load(Path('stage10_results')/oldgrp/(stem+'.npz'))
            assert np.array_equal(Y,old['Y']) and np.array_equal(x,old['x'])
            bdiff=float(np.max(abs(f['price_dense']-old['anchor_price_dense'])));base_diff.append(bdiff)
            print(group,stem,'price baseline max difference',bdiff,'residual Gram and continuous traces verified',flush=True)
        for filename in ('greeks','stress'):
            path=folder/(filename+'.csv')
            if not path.exists():continue
            for r in read(path):
                stem=f"{r['case']}_d{r['d']}_{r['seed']}";m=r['method']
                if filename=='stress':
                    f=load(folder/f'stress_{stem}.npz')
                    for k,v in evaluate(f['Y'],f['U'],f[m]).items():check(v,r[k],'stress')
                    ns+=1
                else:
                    f=load(folder/f"greeks_{r['grid']}_{stem}.npz");i=r['asset'];j=np.searchsorted(f['t'],float(r['tau']));y=f['Y_a'+i][:,j];u=f['U_a'+i][:,j];p=f[m+'_a'+i][:,j]
                    for k,g in enumerate(('delta','gamma')):
                        den=rms(y[:,k]);ab=rms(p[:,k]-y[:,k]);un=rms(u[:,k])
                        check(ab,r[g+'_absolute_rms'],'Greek abs');check(ab/max(den,1e-300),r[g+'_relative_rms'],'Greek rel');check(un/max(den,1e-300),r[g+'_reference_uncertainty'],'Greek uncertainty')
                    ng+=1
    if not a.skip_cost:
        cost=read(ROOT/'cost'/'records.csv');assert len(cost)==48
        for r in cost:
            f=load(ROOT/'cost'/f"F5_d8_{r['seed']}.npz")
            for k,v in evaluate(f['Y'],f['U'],f[r['method']]).items():check(v,r[k],'cost matched price')
            check(np.median(json.loads(r['repeat_seconds'])),r['online_seconds'],'timing median')
            check(float(r['offline_seconds'])+float(r['online_seconds']),r['total_seconds'],'total')
        clean=[dict(r,seed=int(r['seed']),total_seconds=float(r['total_seconds']),online_seconds=float(r['online_seconds'])) for r in cost]
        ff=frontier(clean);logged=read(ROOT/'cost'/'frontier.csv');assert len(ff)==len(logged)
        for r,b in zip(ff,logged):
            for k in ('seed','family','cost_metric','observed_feasible','method'):assert str(r[k])==b[k]
            if r['method']:check(r['seconds'],b['seconds'],'frontier');check(r['relative_rms'],b['relative_rms'],'frontier error')
        print('Matched cost records',len(cost),'threshold/cost frontiers',len(ff))
    print('Verified',n,'price/shape/projection rows,',ng,'Greek rows,',ns,'stress price rows,',ngram,'dual residual screens,',nt,'continuous slabs,',nloc,'independently reconstructed local budget slabs')
    print('Max trace defect',maxtrace,'maximum Stage10 baseline prediction difference',max(base_diff,default=0.))
if __name__=='__main__':main()
