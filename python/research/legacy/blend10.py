"""Reference-blind residual-budgeted blend of two continuous recoveries.
Both have the same lift, compressed span, slab mesh, and price guards.
Triangle inequality on the *independent selection quadrature* gives
||R_blend|| <= (1-alpha)||R_price|| + alpha||R_shape||.
Predeclare allowance 10%; cap alpha at one.  This is an empirical
residual budget, not a certified continuous error or shape guarantee.
"""
from pathlib import Path
import csv,json
import numpy as np
from numpy.testing import assert_allclose
from models import Model
from run_stage6 import evaluate,rms,write_csv
from bounds9 import metrics
from shape10 import shape_metrics
from types import SimpleNamespace
from run_stage7 import bank
from layer8 import short_features
from diag10 import anchors
BUDGET=.1
PRICE='anchor_price_dense';SHAPE='shape_dense';BLEND='residual_budget_blend'
def read(p):
    with open(p,newline='') as f:return list(csv.DictReader(f))
def weight(rp,rs,budget=BUDGET):
    if rp<0 or rs<0 or budget<0:raise ValueError('nonnegative residual norms and budget required')
    return 1. if rs<=rp*(1+budget) else budget*rp/(rs-rp)
def mix(a,b,w):return (1-w)*a+w*b
def raw_values(P,x,assets):
    cfg=SimpleNamespace(switch_pool='dual',switch_order=32,switch_factors=8)
    a,_,_=bank(P,x,cfg);b,_,_=short_features(P,x);c=anchors(P,x,list(assets))[0]
    return np.column_stack((a,b,np.ones(len(x)),c))
def load(p):
    with np.load(p) as f:return {k:f[k] for k in f.files}
def extend(p,keys,w):
    a=load(p)
    for k in keys:a[k.replace(PRICE,BLEND)]=mix(a[k],a[k.replace(PRICE,SHAPE)],w)
    return a
def greek_row(f,r):
    i=r['asset'];j=np.searchsorted(f['t'],float(r['tau']));y=f['Y_a'+i][:,j];u=f['U_a'+i][:,j];p=f[BLEND+'_a'+i][:,j]
    rr=dict(r,method=BLEND)
    for k,m in enumerate(('delta','gamma')):
        den=rms(y[:,k]);ab=rms(p[:,k]-y[:,k]);un=rms(u[:,k])
        rr.update({m+'_relative_rms':ab/max(den,1e-300),m+'_absolute_rms':ab,m+'_reference_rms':den,m+'_reference_uncertainty':un/max(den,1e-300)})
    return rr

def main():
    root=Path('stage10_results');out=root/'blend';out.mkdir(exist_ok=True)
    rs=[];gs=[];ss=[]
    for group in ('f5','f4','regression','scale_50','scale_100'):
        folder=root/group;rows=read(folder/'records.csv')
        for a in [r for r in rows if r['method']==PRICE]:
            ids={k:a[k] for k in ('case','d','seed')};b=next(r for r in rows if all(r[k]==v for k,v in ids.items()) and r['method']==SHAPE)
            P=Model(a['case'],int(a['d']));stem=f"{P.case}_d{P.d}_{a['seed']}"
            rp,rs0=float(a['independent_residual_score']),float(b['independent_residual_score']);alpha=weight(rp,rs0)
            upper=mix(rp,rs0,alpha)
            # Weight computed BEFORE reading any price or Greek targets.
            assert upper<=rp*(1+BUDGET+1e-12)
            f=extend(folder/(stem+'.npz'),[PRICE],alpha)
            sh=extend(folder/('shape_'+stem+'.npz'),[PRICE+'_delta',PRICE+'_gamma'],alpha)
            cf=load(folder/('coeff_'+stem+'.npz'));assert_allclose(cf[PRICE+'_C'],cf[SHAPE+'_C'],atol=1e-14)
            cf[BLEND+'_C']=cf[PRICE+'_C'];cf[BLEND+'_Z']=mix(cf[PRICE+'_Z'],cf[SHAPE+'_Z'],alpha)
            x,t,Y,U,p=(f[k] for k in ('x','t','Y','U',BLEND));phi=raw_values(P,x,cf['assets'])@cf[BLEND+'_C']
            assert_allclose(phi@cf[BLEND+'_Z']+f['ell'],p,atol=1e-13)
            primary=[np.flatnonzero(t==s)[0] for s in __import__('models').TIMES[1:]]
            Q,s,_=np.linalg.svd(phi,full_matrices=False);Q=Q[:,s>s[0]*1e-11];den=rms(Y[:,primary])
            projection=Q@(Q.T@(Y[:,primary]-f['ell'][:,primary]));pe=rms(projection+f['ell'][:,primary]-Y[:,primary])/den
            gap=rms(p[:,primary]-f['ell'][:,primary]-projection)/den;ev=evaluate(Y,U,p);e=ev['relative_rms']
            near=(t>0)&(t<=.01)
            row=dict(ids,group=group,method=BLEND,rank=a['rank'],weight=alpha,relative_budget=BUDGET,
                residual_price=rp,residual_shape=rs0,independent_residual_upper_bound=upper,
                offline_seconds_upper=sum(float(q['offline_seconds']) for q in [a,b]), # duplicated setup intentionally
                online_seconds_estimate=float(a['online_seconds']),offline_cost_note='sum of both parent fits; common setup counted twice',
                guard_price_max_upper=mix(float(a['guard_max_price']),float(b['guard_max_price']),alpha),
                guard_shape_max_upper=mix(float(a['guard_max_shape']),float(b['guard_max_shape']),alpha),
                audit_price_max_upper=mix(float(a['audit_max_price']),float(b['audit_max_price']),alpha),
                audit_shape_max_upper=mix(float(a['audit_max_shape']),float(b['audit_max_shape']),alpha),
                **ev,**metrics(P,x,t,p),**shape_metrics(P,x,t,sh['assets'],sh[BLEND+'_delta'],sh[BLEND+'_gamma']),
                projection_rms=pe,recovery_gap=gap,pythagorean_defect=abs(e*e-pe*pe-gap*gap)/max(e*e,1e-300),
                near_absolute_rms=rms(p[:,near]-Y[:,near]),maturity_absolute_rms=rms(p[:,0]-Y[:,0]))
            rs.append(row);np.savez_compressed(out/(stem+'.npz'),**{k:f[k] for k in ('x','t','Y','U','ell',BLEND)})
            np.savez_compressed(out/('coeff_'+stem+'.npz'),**{k:cf[k] for k in ('assets','t',BLEND+'_C',BLEND+'_Z')})
            np.savez_compressed(out/('shape_'+stem+'.npz'),**{k:sh[k] for k in ('x','t','assets',BLEND+'_delta',BLEND+'_gamma')})
            for tag in ('frozen','stress'):
                file=folder/(f'greeks_{tag}_{stem}.npz')
                if not file.exists():continue
                z=load(file);keys=[k for k in z if k.startswith(PRICE+'_a')]
                for k in keys:z[k.replace(PRICE,BLEND)]=mix(z[k],z[k.replace(PRICE,SHAPE)],alpha)
                np.savez_compressed(out/file.name,**{k:v for k,v in z.items() if not k.startswith((PRICE+'_a',SHAPE+'_a','stage9_lower_a','anchor_unconstrained_a','shape_coarse_a'))})
                gs.extend(greek_row(z,r) for r in read(folder/'greeks.csv') if r['method']==PRICE and r['grid']==tag and all(r[k]==v for k,v in ids.items()))
            file=folder/('stress_'+stem+'.npz')
            if file.exists():
                s=extend(file,[PRICE],alpha)
                ss.append(dict(ids,method=BLEND,**evaluate(s['Y'],s['U'],s[BLEND])))
                np.savez_compressed(out/file.name,**{k:s[k] for k in ('x','t','Y','U',BLEND)})
            print(stem,'alpha',alpha,'price',e,'delta−',row['delta_lower_fraction'],'convex−',row['convex_fraction'])
    write_csv(out/'records.csv',rs);write_csv(out/'greeks.csv',gs);write_csv(out/'stress.csv',ss)
if __name__=='__main__':main()
