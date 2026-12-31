"""Create paired research summaries and non-misleading accuracy/cost plots
from archived Stage 13 results. Primary vs exploratory kept distinct."""
from pathlib import Path
import csv,math
import numpy as np
from scipy.stats import spearmanr
from run_stage6 import write_csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path('stage13_results')
def read(p):return list(csv.DictReader(open(p)))
def collect(folder,suffix):
    rows=[]
    for p in sorted(folder.glob('*_'+suffix+'.csv')):rows.extend(read(p))
    return rows
def f(row,k):return float(row[k])
def med(rows,k):return float(np.median([f(r,k) for r in rows]))
def group(rows,keys):
    ans={}
    for r in rows:ans.setdefault(tuple(r[k] for k in keys),[]).append(r)
    return ans
def stats(rows,keys,columns):
    out=[]
    for key,rr in group(rows,keys).items():
        row=dict(zip(keys,key),n=len(rr))
        for k in columns:
            v=np.array([float(r[k]) for r in rr if r.get(k,'')!=''])
            if len(v):row.update({k+'_median':float(np.median(v)),k+'_min':float(v.min()),k+'_max':float(v.max())})
        out.append(row)
    return out

def main():
    out=ROOT/'summary';out.mkdir(exist_ok=True)
    R=collect(ROOT/'main','records')
    D=collect(ROOT/'main','direct');G=collect(ROOT/'main','graph');T=collect(ROOT/'main','transport');P=collect(ROOT/'main','pointwise');S=collect(ROOT/'main','slabs')
    E=collect(ROOT/'post_screen','records') if (ROOT/'post_screen').exists() else []
    EG=collect(ROOT/'post_screen','graph') if (ROOT/'post_screen').exists() else []
    ET=collect(ROOT/'post_screen','transport') if (ROOT/'post_screen').exists() else []
    EP=collect(ROOT/'post_screen','pointwise') if (ROOT/'post_screen').exists() else []
    ES=collect(ROOT/'post_screen','slabs') if (ROOT/'post_screen').exists() else []
    POST=E.copy()
    TE=collect(ROOT/'transport_design','records')
    E+=TE
    EG += [dict(r,design='transport_design') for r in collect(ROOT/'transport_design','graph')]
    ET+=collect(ROOT/'transport_design','transport')
    EP+=collect(ROOT/'transport_design','pointwise')
    ES+=collect(ROOT/'transport_design','slabs')
    regression=collect(ROOT/'regression','records') if (ROOT/'regression').exists() else []
    cols=['relative_rms','narrow_relative_rms','near_rms','narrow_near_rms','projection_rms','recovery_gap','narrow_projection_rms','narrow_recovery_gap','reference_uncertainty','narrow_reference_uncertainty','lower_fraction','lower_rms','narrow_lower_fraction','negative_fraction','guard_max','audit_max','mean_alpha','max_budget_ratio','rank','offline_seconds','online_seconds','total_seconds']
    M=stats(R,['case','d','method'],cols);ME=stats(E,['case','d','method'],cols);MD=stats(D,['case','d','method'],['relative_rms','near_rms','reference_uncertainty','online_seconds','total_seconds'])
    for name,rows in [('main_medians',M),('exploratory_medians',ME),('direct_medians',MD),('regression',regression),('all_main_records',R),('all_post_screen_records',POST),('all_transport_design_records',TE)]:write_csv(out/(name+'.csv'),rows)
    # Paired comparisons: price and narrow law gains; avoid averaging ratios
    # dominated by catastrophic uniform seed, retain worst-seed errors.
    pairs=[]
    for rr in group(R+E,['case','d','seed']).values():
        base={x['method']:x for x in rr}
        for k in ('fixed_free','adaptive_free','screened_free','post_screen_free','fixed_budget','screened_budget','post_screen_budget','transport_design_free','transport_design_budget'):
            if k not in base:continue
            other=base[k];b=base['uniform_free'];c=base['adaptive_free']
            pairs.append(dict(case=b['case'],d=b['d'],seed=b['seed'],method=k,fixed_ratio=f(other,'relative_rms')/max(f(b,'relative_rms'),1e-300),narrow_ratio=f(other,'narrow_relative_rms')/max(f(b,'narrow_relative_rms'),1e-300),
                         adaptive_price_ratio=f(other,'relative_rms')/max(f(c,'relative_rms'),1e-300),adaptive_narrow_ratio=f(other,'narrow_relative_rms')/max(f(c,'narrow_relative_rms'),1e-300)))
    write_csv(out/'paired.csv',pairs)
    # Finite graph amplification on calibration vs genuinely new state laws.
    gp=[]
    for study,gg in [('primary',G),('exploratory',EG)]:
        gg=[dict(r,design=r.get('design','post_screen')) for r in gg]
        for key,rr in group(gg,['case','d','seed','design']).items():
            a=[r for r in rr if r['law'].startswith('cal_')];v=[r for r in rr if not r['law'].startswith('cal_')]
            gp.append(dict(zip(['case','d','seed','design'],key),study=study,calibration_spectral_max=max(f(r,'spectral_ratio') for r in a),independent_spectral_max=max(f(r,'spectral_ratio') for r in v),
                           calibration_max_leverage=max(f(r,'max_leverage') for r in a),independent_max_leverage=max(f(r,'max_leverage') for r in v)))
    write_csv(out/'graph_peak.csv',gp)
    write_csv(out/'graph_medians.csv',stats(gp,['case','d','design'],['calibration_spectral_max','independent_spectral_max','calibration_max_leverage','independent_max_leverage']))
    pp=[]
    for key,rr in group(P+EP,['case','d','seed','method']).items():
        pp.append(dict(zip(['case','d','seed','method'],key),max_abs_residual=max(f(r,'max_abs_residual') for r in rr),max_q99_state_peak=max(f(r,'q99_state_peak') for r in rr),max_space_time_rms=max(f(r,'space_time_rms') for r in rr)))
    write_csv(out/'residual_peak.csv',pp)
    write_csv(out/'residual_peak_medians.csv',stats(pp,['case','d','method'],['max_abs_residual','max_q99_state_peak','max_space_time_rms']))
    # Duhamel estimator is population inequality but finite sample is not
    # a certified bound; include both underestimates and overestimates.
    est=[]
    for study,ts in [('primary',T),('exploratory',ET)]:
        for key,rr in group(ts,['case','d','method']).items():
            a=np.array([f(r,'actual_rms') for r in rr]);b=np.array([f(r,'transport_bound') for r in rr]);ef=b/np.maximum(a,1e-300)
            fx=np.array([f(r,'fixed_bound') for r in rr]);term=np.array([f(r,'terminal_bound') for r in rr])
            est.append(dict(zip(['case','d','method'],key),study=study,n=len(rr),effectivity_median=np.median(ef),effectivity_min=ef.min(),effectivity_max=ef.max(),underestimate_count=int(np.sum(ef<1)),fixed_underestimate_count=int(np.sum(fx<a)),terminal_underestimate_count=int(np.sum(term<a)),spearman=spearmanr(a,b).statistic,min_ess=min(f(r,'ess_min') for r in rr)))
    write_csv(out/'estimator_summary.csv',est)
    budget=[]
    for key,rr in group([r for r in S+ES if r.get('alpha','')!=''],['case','d','seed','method']).items():
        ratios=[f(r,k.replace('free','accepted'))/max(f(r,k),1e-300) for r in rr for k in r if k.startswith('free_law') and r[k]!='']
        budget.append(dict(zip(['case','d','seed','method'],key),slabs=len(rr),alpha_median=med(rr,'alpha'),fraction_capped=np.mean([f(r,'alpha')<1-1e-10 for r in rr]),max_ratio=max(ratios),
                           max_guard_increase=max(f(r,'accepted_guard_rms')-f(r,'free_guard_rms') for r in rr)))
    write_csv(out/'budget_summary.csv',budget)
    # Pareto frontiers at exactly same states/times per seed for first and
    # repeated batches. No inference amortization when x is unchanged.
    front=[];breaks=[]
    for key,rr in group(R+E+D,['case','d','seed']).items():
        for B in (1,10,100,1000):
            cost=np.array([f(r,'offline_seconds')/B+f(r,'online_seconds') for r in rr]);err=np.array([f(r,'relative_rms') for r in rr])
            for i,r in enumerate(rr):
                dom=np.any((cost<=cost[i])&(err<=err[i])&((cost<cost[i])|(err<err[i])))
                front.append(dict(zip(['case','d','seed'],key),method=r['method'],batches=B,amortized_seconds=cost[i],relative_rms=err[i],pareto=int(not dom),reference_uncertainty=r['reference_uncertainty']))
        comp=[r for r in rr if r['method'].startswith('direct_') or r['method']=='analytic']
        for r in [r for r in rr if float(r['offline_seconds'])>0]:
            for c in comp:
                delta=f(c,'online_seconds')-f(r,'online_seconds');compatible=f(r,'relative_rms')<=f(c,'relative_rms')
                breaks.append(dict(zip(['case','d','seed'],key),method=r['method'],competitor=c['method'],accuracy_compatible=int(compatible),breakeven_batches=math.ceil(f(r,'offline_seconds')/delta) if delta>0 and compatible else '',direct_error=c['relative_rms'],brace_error=r['relative_rms']))
    write_csv(out/'cost_frontier.csv',front);write_csv(out/'breakeven.csv',breaks)
    if (ROOT/'propagation/records.csv').exists():
        pr=read(ROOT/'propagation/records.csv')
        write_csv(out/'propagation_medians.csv',stats(pr,['case','d','design'],['min_projected_generator_real','max_step_norm','max_step_spectral_radius','max_prefix_log10_norm','final_prefix_log10_norm']))
    if (ROOT/'greeks/records.csv').exists():
        gr=read(ROOT/'greeks/records.csv')
        cols_g=[k for k in gr[0] if k.endswith('_rms') or k.endswith('_uncertainty')]
        write_csv(out/'greek_medians.csv',stats(gr,['case','d','method','law'],cols_g))
    if not R:return
    cases=[('F4','8'),('F5','8'),('F5','50'),('F5','100')]
    titles=['F4 · 8D maximum','F5 · 8D spread','F5 · 50D spread','F5 · 100D spread']
    labels=['Uniform','Fixed interface','Adaptive','Raw + final screen','Final-only screen','Transport design']
    meth=['uniform_free','fixed_free','adaptive_free','screened_free','post_screen_free','transport_design_free']
    colors=['#5872A4','#1A826D','#DB8843'];plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    for metric,filename,heading in [('relative_rms','pricing.png','Independent target-law relative RMS'),('narrow_relative_rms','narrow.png','Independent narrow-interface relative RMS')]:
        fig,ax=plt.subplots(2,2,figsize=(13,8),layout='constrained')
        for a,k,title in zip(ax.flat,cases,titles):
            z=[r for r in R+E if (r['case'],r['d'])==k];m=[m for m in meth if any(r['method']==m for r in z)]
            for i,(seed,cl) in enumerate(zip(sorted({r['seed'] for r in z}),colors)):
                vals=[next((f(r,metric) for r in z if r['seed']==seed and r['method']==mm),np.nan) for mm in m]
                a.plot(range(len(m)),vals,marker='o',label=seed,color=cl,alpha=.85)
            a.set_title(title);a.set_yscale('log');a.set_xticks(range(len(m)),labels[:len(m)],rotation=13,ha='right');a.set_ylabel('Relative RMS');a.grid(axis='y',alpha=.2)
            if z:
                unc=med(z,'reference_uncertainty' if metric=='relative_rms' else 'narrow_reference_uncertainty')
                if unc>0:a.axhline(unc,ls=':',color='#444',label='Ref. uncertainty (median)')
            if a is ax.flat[0]:a.legend(frameon=False,fontsize=8)
        fig.suptitle(heading+' · paired new seeds (screening and transport follow-ups exploratory)',fontsize=15);fig.savefig(out/filename,dpi=160,bbox_inches='tight');plt.close(fig)
    fig,ax=plt.subplots(2,2,figsize=(13,8),layout='constrained')
    for a,k,title in zip(ax.flat,cases,titles):
        z=[r for r in gp if (r['case'],r['d'])==k];designs=['uniform','fixed','adaptive','screened','post_screen','transport_design'];designs=[d for d in designs if any(r['design']==d for r in z)]
        for i,metric in enumerate(('calibration_spectral_max','independent_spectral_max')):
            y=[med([r for r in z if r['design']==d],metric) for d in designs]
            a.plot(range(len(y)),y,marker='o',color=['#5872A4','#DB8843'][i],label=['Calibration laws','New audit laws'][i])
        a.axhline(np.sqrt(17),color='#333',ls='--',label='Finite calibration cap (screened)');a.set_yscale('log');a.set_title(title);a.set_xticks(range(len(designs)),labels[:len(designs)],rotation=13,ha='right');a.set_ylabel('Max spectral ratio (median)');a.grid(axis='y',alpha=.2)
        if a is ax.flat[0]:a.legend(frameon=False,fontsize=8)
    fig.suptitle('Operator-graph transfer: finite calibration cap is not a held-out guarantee',fontsize=15);fig.savefig(out/'graph_transfer.png',dpi=160,bbox_inches='tight');plt.close(fig)
    if (ROOT/'propagation/records.csv').exists():
        fig,ax=plt.subplots(2,2,figsize=(13,8),layout='constrained')
        names=['uniform','fixed','adaptive','screened','post_screen','transport_design']
        for a,k,title in zip(ax.flat,cases,titles):
            z=[r for r in pr if (r['case'],r['d'])==k];ds=[d for d in names if any(r['design']==d for r in z)]
            for seed,clr in zip(sorted({r['seed'] for r in z}),colors):
                a.plot(range(len(ds)),[next(f(r,'max_prefix_log10_norm') for r in z if r['seed']==seed and r['design']==d) for d in ds],marker='o',color=clr,label=seed)
            a.set_title(title);a.set_xticks(range(len(ds)),labels[:len(ds)],rotation=13,ha='right');a.set_ylabel('log10 max prefix graph norm');a.axhline(2,ls=':',color='#444',label='Exploratory preflight threshold');a.grid(axis='y',alpha=.2)
            if a is ax.flat[0]:a.legend(frameon=False,fontsize=8)
        fig.suptitle('Actual homogeneous free slab propagation · paired seeds',fontsize=15);fig.savefig(out/'propagation.png',dpi=160,bbox_inches='tight');plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    for a,k in zip(ax,cases[2:]):
        rr=[r for r in M+ME+MD if (r['case'],r['d'])==k]
        for r in rr:
            m=r['method'];direct=m.startswith('direct_');primary=m in ('uniform_free','fixed_free','adaptive_free','screened_free','post_screen_free','transport_design_free')
            if not (direct or primary):continue
            x=r['online_seconds_median'];y=r['relative_rms_median'];a.scatter(x,y,color='#DB8843' if direct else '#5872A4',marker='o' if direct else 's')
            a.annotate(m.replace('direct_rqmc_','RQMC ').replace('_free','').replace('_',' '),(x,y),xytext=(5,4),textcoords='offset points',fontsize=8)
        a.set_xscale('log');a.set_yscale('log');a.set_xlabel('Online seconds per fixed-state batch');a.set_ylabel('Relative RMS');a.set_title(f'F5 · {k[1]}D');a.grid(alpha=.2)
    fig.suptitle('Online cost versus accuracy · setup costs excluded here; included in CSV frontiers',fontsize=13);fig.savefig(out/'high_dim_cost.png',dpi=160,bbox_inches='tight');plt.close(fig)
    print('summary regenerated',len(R),'primary rows',len(POST),'post-only rows',len(TE),'transport-design rows')
if __name__=='__main__':main()
