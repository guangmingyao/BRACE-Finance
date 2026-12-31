"""Reproducible stage 9 summaries from saved experiment arrays/CSV."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_stage6 import write_csv
ROOT=Path('stage9_results');OUT=ROOT/'summary'
GROUPS=['f5','f4','f4_perturb','regression','scale_50_interface','scale_100_interface','adaptive']
def read(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def aggregate(rows,keys,metrics):
    ans=[]
    for key in sorted(set(tuple(r[k] for k in keys) for r in rows)):
        rr=[r for r in rows if tuple(r[k] for k in keys)==key];row=dict(zip(keys,key),n=len(rr))
        for m in metrics:
            v=[float(r[m]) for r in rr if r.get(m,'')!='' and np.isfinite(float(r[m]))]
            row[m]=float(np.median(v)) if v else ''
        ans.append(row)
    return ans
PRICE=['relative_rms','near_rms','near_absolute_rms','maturity_absolute_rms','projection_rms','recovery_gap','reference_uncertainty','fine_audit_rms','fine_reference_uncertainty',
       'negative_fraction','negative_fraction_1e8','negative_rms','lower_fraction','lower_rms','upper_fraction','upper_rms','guard_max_violation','failed_slabs','repair_total',
       'offline_seconds','online_seconds','total_seconds','independent_residual_score','selection_score','total_training_points']
GREEK=['delta_relative_rms','gamma_relative_rms','delta_absolute_rms','gamma_absolute_rms','delta_reference_rms','gamma_reference_rms','delta_reference_uncertainty','gamma_reference_uncertainty']
def main():
    OUT.mkdir(exist_ok=True);prices=[];greeks=[];stress=[]
    for g in GROUPS:
        for r in read(ROOT/g/'records.csv'):prices.append(dict(experiment=g,**r))
        for fn,l in [('greeks',greeks),('stress',stress)]:
            p=ROOT/g/(fn+'.csv')
            if p.exists():l.extend(dict(experiment=g,**r) for r in read(p))
    write_csv(OUT/'all_prices.csv',prices);write_csv(OUT/'all_greeks.csv',greeks);write_csv(OUT/'all_stress_prices.csv',stress)
    pm=aggregate(prices,['experiment','case','d','method'],PRICE)
    gm=aggregate(greeks,['experiment','case','d','method','grid','tau'],GREEK)
    sm=aggregate(stress,['experiment','case','d','method'],PRICE)
    for a,name in [(pm,'price_medians'),(gm,'greek_medians'),(sm,'stress_price_medians')]:write_csv(OUT/(name+'.csv'),a)
    def get(g,m):return next(r for r in pm if r['experiment']==g and r['method']==m)
    fig,ax=plt.subplots(1,2,figsize=(12,4.7),layout='constrained')
    m=('lift36','lift37_constant','positive37','lower37')
    names=('Stage 8 lift (36)','Lift + constant','Sample positivity','Sample lower bounds')
    idx=np.arange(3);width=.19
    for j,(method,label) in enumerate(zip(m,names)):
        rows=[get(g,method) for g in ('f5','scale_50_interface','scale_100_interface')]
        ax[0].bar(idx+(j-1.5)*width,[r['negative_fraction']*100 for r in rows],width,label=label)
        ax[1].bar(idx+(j-1.5)*width,[r['relative_rms'] for r in rows],width,label=label)
    for a in ax:a.set_xticks(idx,['8D','50D','100D']);a.grid(axis='y',alpha=.2)
    ax[0].set(title='F5: held-out negative-price fraction',ylabel='Percent (< −1e−10)');ax[1].set(title='F5: primary price accuracy',ylabel='Relative RMS')
    ax[0].legend(fontsize=8);fig.savefig(OUT/'bounds_and_accuracy.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(12,4.7),layout='constrained')
    for exp,method,label,style in [('f4','short24','Stage 8 short24','--'),('f4','lift36','Independent lift','-'),('f4','positive37','Independent + positivity','-'),('f4','lower37','Independent + lower bound','-'),('f4_perturb','positive37','Covariance Taylor + positivity','-.')]:
        g=sorted([r for r in gm if r['experiment']==exp and r['grid']=='stress' and r['method']==method],key=lambda r:float(r['tau']))
        ax[0].loglog([float(r['tau']) for r in g],[r['gamma_relative_rms'] for r in g],style,marker='o',label=label)
    ax[0].set(title='F4: independent near-switching stress states',xlabel='Time to maturity',ylabel='Gamma relative RMS');ax[0].legend(fontsize=7);ax[0].grid(alpha=.2,which='both')
    a=read(ROOT/'adaptive'/'allocations.csv');ind=np.arange(len(a));w=.23
    vals=[[float(r[k])/float(r['independent_fixed']) for r in a] for k in ('independent_raw','independent_shrink')]
    ax[1].bar(ind-w/2,vals[0],w,label='Raw adapted mixture');ax[1].bar(ind+w/2,vals[1],w,label='Shrunk mixture')
    ax[1].axhline(1,color='black',lw=1);ax[1].set_xticks(ind,[f"{r['d']}D\n{r['seed']}" for r in a]);ax[1].set(title='Adaptive independent second-moment audit',ylabel='Ratio to fixed mixture');ax[1].legend(fontsize=8)
    fig.savefig(OUT/'switching_and_adaptation.png',dpi=180);plt.close(fig)
    ap=ROOT/'amortization'/'records.csv'
    if ap.exists():
        ar=read(ap);fig,ax=plt.subplots(1,2,figsize=(10,4.4),layout='constrained')
        for method,label in [('BRACE_lower37','BRACE lower37'),('collective_4096x2','Collective 4096×2'),('collective_16384x2','Collective 16384×2')]:
            z=sorted([r for r in ar if r['method']==method],key=lambda r:int(r['queries']))
            for a,key in zip(ax,['online_seconds','total_seconds']):
                a.loglog([int(r['queries']) for r in z],[float(r[key]) for r in z],marker='o',label=label)
        for a,title in zip(ax,['Online queries only','Offline + online']):a.set(title=title,xlabel='Query states (9 times each)',ylabel='Seconds');a.grid(alpha=.2,which='both')
        ax[0].legend(fontsize=8);fig.savefig(OUT/'amortization.png',dpi=180);plt.close(fig)
    for exp in ('f5','scale_50_interface','scale_100_interface','f4','f4_perturb'):
        print(exp)
        for r in [z for z in pm if z['experiment']==exp and z['method'] in ('short24','lift36','lift37_constant','positive37','lower37','box37')]:
            print(r['method'],*(f'{r[k]:.6g}' if r[k]!='' else '-' for k in ('relative_rms','near_rms','negative_fraction','lower_fraction','total_seconds')))
if __name__=='__main__':main()
