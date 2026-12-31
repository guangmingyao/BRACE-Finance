"""Reproducible tables and publication-oriented plots from Stage 12 CSVs."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import csv
import numpy as np
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_stage6 import write_csv,rms
ROOT=Path('stage12_results')
def read(p):return list(csv.DictReader(open(p)))
def vals(rows,k):return np.array([float(r[k]) for r in rows])
def med(rows,k):return float(np.median(vals(rows,k)))
def main():
    out=ROOT/'summary';out.mkdir(exist_ok=True)
    r=read(ROOT/'f4/records.csv');dr=read(ROOT/'f4/direct.csv');b=read(ROOT/'budget/records.csv');sr=read(ROOT/'f4/stress.csv');g=read(ROOT/'f4/greeks.csv')
    rows=[];groups=list(dict.fromkeys(i['method'] for i in r+dr+b))
    for m in groups:
        a=[i for i in r+dr+b if i['method']==m]
        d=dict(method=m,n_seeds=len(a))
        for k in ('relative_rms','near_rms','projection_rms','recovery_gap','residual_rms','lower_fraction','lower_rms','negative_fraction','offline_seconds','online_seconds','total_seconds','alpha','guard_rms_before','guard_rms_after'):
            if k in a[0] and a[0][k]!='':d[k+'_median']=med(a,k)
        d['relative_rms_min']=float(vals(a,'relative_rms').min());d['relative_rms_max']=float(vals(a,'relative_rms').max())
        s=[i for i in sr if i['method']==m]
        if s:d['stress_rms_median']=med(s,'relative_rms')
        elif 'stress_relative_rms' in a[0]:d['stress_rms_median']=med(a,'stress_relative_rms')
        for tag in ('frozen','stress'):
            z=[i for i in g if i['method']==m and i['grid']==tag and float(i['tau']) in (.01,.05,.25,.5,1.)]
            if z:
                for k in ('delta_relative_rms','gamma_relative_rms'):d[tag+'_'+k+'_median']=med(z,k)
        rows.append(d)
    write_csv(out/'f4_medians.csv',rows)
    paired=[]
    for seed in (42,142,242):
        z=[i for i in r if int(i['seed'])==seed];a=next(i for i in z if i['method']=='t00_free')
        for m in ('t50_free','t75_free','t75_lower'):
            c=next(i for i in z if i['method']==m);paired.append(dict(seed=seed,method=m,**{k+'_ratio':float(c[k])/float(a[k]) for k in ('relative_rms','near_rms','projection_rms','recovery_gap','total_seconds')}))
    write_csv(out/'paired.csv',paired)
    # Time/error nondominance on identical 256 points and all TALL outputs.
    frontier=[]
    for seed in (42,142,242):
        z=[i for i in r+b+dr if int(i['seed'])==seed]
        for k in ('total_seconds','online_seconds'):
            for a in z:
                t,p=float(a[k]),float(a['relative_rms']);dom=[i['method'] for i in z if float(i[k])<=t and float(i['relative_rms'])<=p and (float(i[k])<t or float(i['relative_rms'])<p)]
                frontier.append(dict(seed=seed,budget=k,method=a['method'],seconds=t,relative_rms=p,pareto=not dom,dominated_by=';'.join(dom)))
    write_csv(out/'cost_frontier.csv',frontier)
    est=[];env=[];curves={}
    for study in ('estimator','estimator_refined'):
        ar=read(ROOT/study/'records.csv');curves[study]=ar
        for group in ['all']+sorted(set(i['group'] for i in ar)):
            a=ar if group=='all' else [i for i in ar if i['group']==group]
            E=vals(a,'actual_rms');bias=vals(a,'actual_bias');signed=vals(a,'signed_bias')
            for k in ('transport_bound','fixed_bound','terminal_bound'):
                e=vals(a,k);ef=e/np.maximum(E,1e-300)
                est.append(dict(study=study,group=group,estimator=k,n=len(a),median_effectivity=np.median(ef),min_effectivity=ef.min(),underestimate_fraction=np.mean(ef<1),spearman=spearmanr(E,e).statistic,
                                min_ess=vals(a,'ess_min').min(),min_mass=vals(a,'mass_min').min(),max_mass=vals(a,'mass_max').max(),
                                signed_bias_absolute_rms=rms(signed-bias),signed_bias_same_sign_fraction=np.mean(signed*bias>0)))
            # Group replicate results only here; max is descriptive, NOT a confidence bound.
            ids=list(dict.fromkeys((i['group'],i['case'],i['d'],i['seed'],i['method'],i['tau']) for i in a))
            for k in ('transport_bound','fixed_bound','terminal_bound'):
                e=[]
                for key in ids:
                    q=[i for i in a if tuple(i[z] for z in ('group','case','d','seed','method','tau'))==key]
                    e.append(max(vals(q,k))/max(float(q[0]['actual_rms']),1e-300))
                env.append(dict(study=study,group=group,estimator=k,n=len(e),median_max_replicate_effectivity=np.median(e),min_max_replicate_effectivity=min(e),underestimate_fraction=np.mean(np.asarray(e)<1)))
    write_csv(out/'estimator_summary.csv',est);write_csv(out/'replicate_envelope.csv',env)
    # Matched configurations for sampling-refinement diagnostics.
    coarse,refined=curves['estimator'],curves['estimator_refined'];compare=[]
    keys=list(dict.fromkeys(tuple(i[k] for k in ('group','case','d','seed','method','tau')) for i in refined))
    for key in keys:
        filt=lambda a:[i for i in a if tuple(i[k] for k in ('group','case','d','seed','method','tau'))==key]
        a,z=filt(coarse),filt(refined)
        if not a:continue
        compare.append(dict(zip(('group','case','d','seed','method','tau'),key),coarse_mean=vals(a,'transport_bound').mean(),fine_mean=vals(z,'transport_bound').mean(),coarse_max=vals(a,'transport_bound').max(),fine_max=vals(z,'transport_bound').max(),actual_rms=float(a[0]['actual_rms'])))
    write_csv(out/'refinement_matched.csv',compare)
    # Compact plots: explicit truth comparison and empirical-not-certified estimate.
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150})
    fig,ax=plt.subplots(1,2,figsize=(11,4.3),layout='constrained')
    colors=['#344B74','#3C8C91','#E28135'];names=['t00_free','t50_free','t75_free'];lab=['Diagonal','50% factor','75% factor']
    for a1,key,title in [(ax[0],'relative_rms','F4 relative RMS: paired seeds'),(ax[1],'projection_rms','Projection and recovery components')]:
        if a1 is ax[0]:
            for seed,cl in zip((42,142,242),('#344B74','#3C8C91','#9B759B')):
                zu=[next(float(i[key]) for i in r if i['method']==m and int(i['seed'])==seed) for m in names]
                a1.plot(range(3),zu,color=cl,alpha=.8,marker='o',lw=1,label=str(seed))
            a1.plot(range(3),[med([i for i in r if i['method']==m],key) for m in names],color='#E28135',marker='D',lw=2.5,label='median');a1.legend(title='Seed',frameon=False)
        else:
            x=np.arange(3);p=[med([i for i in r if i['method']==m],'projection_rms') for m in names];q=[med([i for i in r if i['method']==m],'recovery_gap') for m in names]
            a1.bar(x-.18,p,.36,label='Projection',color='#344B74');a1.bar(x+.18,q,.36,label='Recovery gap',color='#3C8C91');a1.legend(frameon=False)
        a1.set_xticks(range(3),lab);
        if a1 is ax[0]:a1.set_yscale('log')
        else:a1.set_ylim(bottom=0);a1.ticklabel_format(axis='y',style='sci',scilimits=(-4,-4))
        a1.set_ylabel('Relative RMS');a1.set_title(title);a1.grid(axis='y',alpha=.18)
    fig.savefig(out/'f4_projection.png',bbox_inches='tight');plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    for a1,key,title in [(ax[0],'total_seconds_median','First batch: setup + inference'),(ax[1],'online_seconds_median','Subsequent batch: inference')]:
        for m,color,marker in [('direct_','#344B74','o'),('t00_','#718E9C','s'),('t50_','#3C8C91','s'),('t75_','#E28135','s')]:
            z=[i for i in rows if i['method'].startswith(m) and 'no_defect' not in i['method']]
            for i in z:
                a1.scatter(i[key],i['relative_rms_median'],color=color,marker=marker,s=38,label={'direct_':'Direct quadrature','t00_':'Diagonal lift','t50_':'50% factor','t75_':'75% factor'}[m] if i is z[0] else None)
                if i['method'].startswith('direct_'):
                    a1.annotate(i['method'].replace('direct_','').replace('_','×'),(i[key],i['relative_rms_median']),xytext=(4,3),textcoords='offset points',fontsize=7)
        a1.set(xscale='log',yscale='log',xlabel='Seconds per matched batch',ylabel='Relative RMS',title=title);a1.grid(alpha=.2);a1.legend(frameon=False,fontsize=7,loc='lower left')
    fig.savefig(out/'f4_cost.png',bbox_inches='tight');plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(11,4.3),layout='constrained')
    for a1,study in zip(ax,('estimator','estimator_refined')):
        a=curves[study]
        for group in sorted(set(i['group'] for i in a)):
            c={'f4':'#344B74','f5':'#3C8C91','new_f4':'#E28135','regression':'#AD75A1','scale_100':'#808080','scale_50':'#619B50'}[group]
            z=[i for i in a if i['group']==group];a1.scatter(vals(z,'actual_rms'),vals(z,'transport_bound'),s=12,alpha=.55,label=group,color=c)
        lo=min(vals(a,'actual_rms').min(),vals(a,'transport_bound').min());hi=max(vals(a,'actual_rms').max(),vals(a,'transport_bound').max());a1.plot([lo,hi],[lo,hi],ls='--',color='black',lw=1);a1.set(xscale='log',yscale='log',xlabel='Observed absolute RMS',ylabel='Transported residual estimate',title='128 states / 3-node rule' if study=='estimator' else '512 states / 5-node rule');a1.legend(frameon=False,fontsize=8);a1.grid(alpha=.18)
    fig.savefig(out/'transport_estimator.png',bbox_inches='tight');plt.close(fig)
    # New fresh-grid and exploratory stabilization summaries, separate from the predeclared study.
    if (ROOT/'fresh/records.csv').exists():
        rr=read(ROOT/'fresh/records.csv');fresh=[]
        for m in dict.fromkeys(i['method'] for i in rr):
            a=[i for i in rr if i['method']==m];fresh.append(dict(method=m,n_seeds=len(a),relative_rms_median=med(a,'relative_rms'),relative_rms_min=vals(a,'relative_rms').min(),relative_rms_max=vals(a,'relative_rms').max(),near_rms_median=med(a,'near_rms'),reference_difference_median=med(a,'reference_uncertainty')))
        write_csv(out/'fresh_medians.csv',fresh)
    if (ROOT/'stabilized/transport.csv').exists():
        sr=read(ROOT/'stabilized/records.csv');nr=read(ROOT/'stabilized/narrow.csv');tr=read(ROOT/'stabilized/transport.csv');stable=[]
        for m in dict.fromkeys(i['method'] for i in sr):
            a=[i for i in sr if i['method']==m];stable.append(dict(method=m,n_seeds=len(a),**{k+'_median':med(a,k) for k in ('relative_rms','fresh_relative_rms','stress_relative_rms','narrow_relative_rms','guard_max','audit_max','lower_fraction','total_seconds')}))
        write_csv(out/'stable_medians.csv',stable)
        c=[]
        for r in tr:
            if float(r['tau'])!=1.:continue
            seed=int(r['seed']);rep=int(r['rep']);mode=r['method'].split('_')[-1];orig='t75_'+mode
            with np.load(ROOT/'estimator_refined'/f'new_f4_F4_d8_{seed}_r{rep}.npz') as f:
                peak=float(np.max(abs(f[orig])))
            c.append(dict(seed=seed,rep=rep,mode=mode,original_max_residual=peak,stabilized_max_residual=float(r['max_point_residual']),ratio=peak/max(float(r['max_point_residual']),1e-300)))
        write_csv(out/'tail_residual_summary.csv',c)
        fig,ax=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
        for k,(mode,cl) in enumerate([('free','#3C8C91'),('lower','#E28135')]):
            for seed in (42,142,242):
                q=[i for i in nr if int(i['seed'])==seed]
                if not q:continue
                v=[float(next(i['relative_rms'] for i in q if i['method']==m)) for m in ('t75_'+mode,'t75_stable_'+mode)]
                ax[0].plot(np.array([0,1])+.05*(k-.5),v,marker='o',color=cl,alpha=.7,label=mode if seed==42 else None)
            for i in [i for i in c if i['mode']==mode]:
                ax[1].plot(np.array([0,1])+.05*(k-.5),[i['original_max_residual'],i['stabilized_max_residual']],marker='o',color=cl,alpha=.7,label=mode if i['seed']==42 and i['rep']==0 else None)
        for a,title,ylabel in zip(ax,['Independent 256-state narrow-interface grid','Matched 512-state transported audit'],['Relative price RMS','Maximum pointwise residual']):
            a.set_xticks([0,1],['Uniform design','Interface-enriched']);a.set_yscale('log');a.set_ylabel(ylabel);a.set_title(title);a.grid(axis='y',alpha=.2);a.legend(frameon=False)
        fig.savefig(out/'stabilization.png',bbox_inches='tight');plt.close(fig)
    print('summary complete')
if __name__=='__main__':main()
