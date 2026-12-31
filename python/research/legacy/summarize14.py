"""Reproducible primary/exploratory summaries, cost frontiers and policy replay."""
from pathlib import Path
import csv,math,json
import numpy as np
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_stage6 import write_csv
ROOT=Path('stage14_results');OUT=ROOT/'summary'
def read(p):return list(csv.DictReader(open(p)))
def collect(folder,suffix):
    z=[]
    for p in sorted(folder.glob('*_'+suffix+'.csv')):z+=read(p)
    return z
def f(r,k):return float(r[k])
def groups(rows,keys):
    d={}
    for r in rows:d.setdefault(tuple(r[k] for k in keys),[]).append(r)
    return d
def stats(rows,keys,cols):
    z=[]
    for k,rr in groups(rows,keys).items():
        r=dict(zip(keys,k),n=len(rr))
        for c in cols:
            v=[f(q,c) for q in rr if q.get(c,'')!='']
            if v:r.update({c+'_median':float(np.median(v)),c+'_min':min(v),c+'_max':max(v)})
        z.append(r)
    return z
def main():
    OUT.mkdir(exist_ok=True)
    R=collect(ROOT/'main','records');D=collect(ROOT/'main','direct');E=collect(ROOT/'followup','records');RG=collect(ROOT/'regression','records')
    C=collect(ROOT/'causal','records');K=collect(ROOT/'confirmation','records');KD=collect(ROOT/'confirmation','direct')
    G=collect(ROOT/'main','graph');EG=collect(ROOT/'followup','graph')
    T=collect(ROOT/'main','transport');ET=collect(ROOT/'followup','transport')
    S=collect(ROOT/'main','slabs');ES=collect(ROOT/'followup','slabs')
    const=collect(ROOT/'followup','constant')
    cols=['relative_rms','narrow_relative_rms','near_rms','narrow_near_rms','projection_rms','recovery_gap','narrow_projection_rms','narrow_recovery_gap','reference_uncertainty','narrow_reference_uncertainty','rank','interval_log10','prefix_log10','step_norm','step_rho','interior_step_norm','clipped_directions','integrated_training_residual','guard_max','audit_max','endpoint_guard_max','max_endpoint_repair_defect','max_budget_ratio','mean_alpha','lower_fraction','lower_rms','negative_fraction','narrow_lower_fraction','offline_seconds','online_seconds','total_seconds']
    M=stats(R,['case','d','method'],cols);ME=stats(E,['case','d','method'],cols);MD=stats(D,['case','d','method'],['relative_rms','reference_uncertainty','online_seconds','total_seconds'])
    for k,rr in [('main_medians',M),('exploratory_medians',ME),('direct_medians',MD),('main_all',R),('followup_all',E),('regression_all',RG),('constant_transfer',const),('causal_all',C),('causal_medians',stats(C,['case','d','method'],cols+['changed_slabs','fallback'])),('confirmation_all',K),('confirmation_medians',stats(K,['case','d','method'],cols)),('confirmation_direct_medians',stats(KD,['case','d','method'],['relative_rms','reference_uncertainty','online_seconds','total_seconds']))]:write_csv(OUT/(k+'.csv'),rr)
    # Price and recovery comparison at fixed spatial span; keep per-seed.
    pair=[]
    for k,rr in groups(R+E+C+K,['case','d','seed']).items():
        rr={r['method']:r for r in rr}
        for m,b in [('uniform_gate','uniform_free'),('uniform_hom_gate','uniform_free'),('petrov_free','uniform_free'),('petrov_gate','petrov_free'),('adaptive_gate','adaptive_free'),('adaptive_gate_budget','adaptive_gate'),('fixed_gate','fixed_free'),('fixed_gate_budget','fixed_gate'),('exact_petrov_gate','exact_petrov_free'),('exact_adaptive_gate','exact_adaptive_free'),('transport_test_gate','transport_test_free'),('transport_test_gate_budget','transport_test_gate'),('adaptive_causal','adaptive_free'),('fixed_causal','fixed_free'),('uniform_causal','uniform_free'),('transport_free','adaptive_free'),('transport_gate','adaptive_gate')]:
            if m not in rr or b not in rr:continue
            a=rr[m];c=rr[b]
            pair.append(dict(zip(['case','d','seed'],k),method=m,baseline=b,error_ratio=f(a,'relative_rms')/max(f(c,'relative_rms'),1e-300),narrow_error_ratio=f(a,'narrow_relative_rms')/max(f(c,'narrow_relative_rms'),1e-300),recovery_gap_ratio=f(a,'recovery_gap')/max(f(c,'recovery_gap'),1e-300),
                projection_change=f(a,'projection_rms')-f(c,'projection_rms'),log10_interval_reduction=f(c,'interval_log10')-f(a,'interval_log10'),setup_ratio=f(a,'offline_seconds')/max(f(c,'offline_seconds'),1e-300),reference_uncertainty=a['reference_uncertainty']))
    write_csv(OUT/'paired.csv',pair)
    gpeak=[]
    for study,data in [('primary',G),('followup',EG)]:
        for k,rr in groups(data,['case','d','seed','design']).items():
            cal=[r for r in rr if r['law'].startswith('cal_')];test=[r for r in rr if not r['law'].startswith('cal_')]
            gpeak.append(dict(zip(['case','d','seed','design'],k),study=study,calibration_graph_peak=max(f(r,'spectral_ratio') for r in cal),independent_graph_peak=max(f(r,'spectral_ratio') for r in test)))
    write_csv(OUT/'graph_peak.csv',gpeak)
    # Replay Stage13 thresholds on common free candidates only; new rule
    # checks entire interval amplification and sampled interior norm.
    policy=[];checks=[]
    for k,rr in groups(R,['case','d','seed']).items():
        d={r['method']:r for r in rr}
        gp={r['design']:r for r in gpeak if tuple(r[x] for x in ['case','d','seed'])==k and r['study']=='primary'}
        for rule,order in [('stage13_common',['uniform_free','fixed_free','adaptive_free']),('interval_gate',['uniform_free','uniform_gate','petrov_free','petrov_gate','fixed_free','adaptive_free','adaptive_gate'])]:
            cost=0.;sel=None
            for m in order:
                r=d[m];cal=f(gp[r['design']],'calibration_graph_peak')
                if rule=='stage13_common':ok=cal<=8 and f(r,'prefix_log10')<=2 and f(r,'step_norm')<=10
                else:ok=cal<=8 and f(r,'interval_log10')<=1+1e-8 and f(r,'interior_step_norm')<=10
                # Pessimistic standalone candidate work, includes known
                # calibration evaluation and gate construction as measured.
                cost+=f(r,'offline_seconds')+f(r,'policy_diagnostic_seconds')
                checks.append(dict(zip(['case','d','seed'],k),policy=rule,method=m,accepted=int(ok),calibration_peak=cal,interval_log10=r['interval_log10'],prefix_log10=r['prefix_log10'],step_norm=r['step_norm'],interior_step_norm=r['interior_step_norm']))
                if ok:sel=r;break
            policy.append(dict(zip(['case','d','seed'],k),policy=rule,method=sel['method'] if sel else 'flag_no_candidate',conservative_fit_seconds=cost,relative_rms=sel['relative_rms'] if sel else '',narrow_relative_rms=sel['narrow_relative_rms'] if sel else '',reference_uncertainty=sel['reference_uncertainty'] if sel else ''))
    write_csv(OUT/'policy_selection.csv',policy);write_csv(OUT/'policy_checks.csv',checks)
    # Empirical transported estimates (not guaranteed bounds).
    estimates=[]
    for study,data in [('primary',T),('followup',ET),('causal',collect(ROOT/'causal','transport')),('confirmation',collect(ROOT/'confirmation','transport'))]:
        for k,rr in groups(data,['case','d','method']).items():
            a=np.array([f(r,'actual_rms') for r in rr]);b=np.array([f(r,'transport_bound') for r in rr]);e=b/np.maximum(a,1e-300)
            estimates.append(dict(zip(['case','d','method'],k),study=study,n=len(rr),effectivity_median=float(np.median(e)),effectivity_min=float(e.min()),effectivity_max=float(e.max()),underestimates=int(np.sum(b<a)),fixed_underestimates=int(np.sum([f(r,'fixed_bound')<f(r,'actual_rms') for r in rr])),minimum_ess=min(f(r,'ess_min') for r in rr),spearman=float(spearmanr(a,b).statistic)))
    write_csv(OUT/'transport_summary.csv',estimates)
    budget=[]
    for k,rr in groups([r for r in S+ES if r['method'].endswith('budget')],['case','d','seed','method']).items():
        vals=[f(r,c.replace('free','accepted'))/max(f(r,c),1e-300) for r in rr for c in r if c.startswith('free_law') and r[c]!='']
        budget.append(dict(zip(['case','d','seed','method'],k),slabs=len(rr),max_ratio=max(vals),mean_alpha=float(np.mean([f(r,'alpha') for r in rr])),max_endpoint_defect=max(f(r,'guard_endpoint_defect') for r in rr),mean_guard_before=float(np.mean([f(r,'guard_before') for r in rr])),mean_guard_after=float(np.mean([f(r,'guard_after') for r in rr]))))
    write_csv(OUT/'budget_summary.csv',budget)
    # Same state-time batch. Compute per-seed Pareto and break-even only
    # at matched observed accuracy, not across different seeds.
    front=[];breaks=[]
    for k,rr in groups(R+E+C+D+K+KD,['case','d','seed']).items():
        comp=[r for r in rr if r['method'].startswith('direct_')]
        for B in [1,10,100,1000]:
            cost=np.array([f(r,'offline_seconds')/B+f(r,'online_seconds') for r in rr]);err=np.array([f(r,'relative_rms') for r in rr])
            for i,r in enumerate(rr):
                dom=np.any((cost<=cost[i])&(err<=err[i])&((cost<cost[i])|(err<err[i])))
                front.append(dict(zip(['case','d','seed'],k),method=r['method'],batches=B,cost_per_batch=cost[i],relative_rms=err[i],pareto=int(not dom),ref_uncertainty=r['reference_uncertainty']))
        for r in [r for r in rr if f(r,'offline_seconds')>0]:
            for c in comp:
                acc=f(r,'relative_rms')<=f(c,'relative_rms');dt=f(c,'online_seconds')-f(r,'online_seconds')
                breaks.append(dict(zip(['case','d','seed'],k),method=r['method'],competitor=c['method'],accuracy_compatible=int(acc),breakeven_batches=math.ceil(f(r,'offline_seconds')/dt) if acc and dt>0 else '',method_error=r['relative_rms'],direct_error=c['relative_rms']))
    write_csv(OUT/'cost_frontier.csv',front);write_csv(OUT/'breakeven.csv',breaks)
    # Separate Greek outputs from high/low dimensions, if available.
    greeks=[]
    for root in ['greeks100','greeks_other']:
        if (ROOT/root/'records.csv').exists():greeks+=read(ROOT/root/'records.csv')
    write_csv(OUT/'greek_medians.csv',stats(greeks,['case','d','method','law'],['delta_rms','gamma_rms','delta_abs_rms','gamma_abs_rms','delta_uncertainty','gamma_uncertainty']))
    if (ROOT/'greeks_confirmation/records.csv').exists():
        write_csv(OUT/'confirmation_greek_medians.csv',stats(read(ROOT/'greeks_confirmation/records.csv'),['case','d','method','law'],['delta_rms','gamma_rms','delta_abs_rms','gamma_abs_rms','delta_uncertainty','gamma_uncertainty']))
    if not R:return
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    cases=[('F4','8'),('F5','8'),('F5','50'),('F5','100')]
    methods=['uniform_free','uniform_hom_gate','uniform_gate','petrov_free','fixed_free','adaptive_free','adaptive_gate','adaptive_gate_budget']
    labels=['Uniform','Slope-only gate','Affine gate','Petrov','Fixed','Adaptive','Adaptive gate','Gate + guard']
    colors=['#205493','#D97734','#198775']
    for key,title,file in [('relative_rms','Independent target-law relative price RMS','price'),('narrow_relative_rms','Independent narrow-interface relative price RMS','narrow'),('interval_log10','Maximum homogeneous graph amplification over all intervals','interval')]:
        fig,axs=plt.subplots(2,2,figsize=(14,8),layout='constrained')
        for a,case in zip(axs.flat,cases):
            rr=[r for r in R if (r['case'],r['d'])==case]
            if not rr:continue
            for seed,cl in zip(sorted({r['seed'] for r in rr}),colors):
                vals=[next((f(r,key) for r in rr if r['method']==m and r['seed']==seed),np.nan) for m in methods]
                a.plot(range(len(vals)),vals,marker='o',color=cl,label=seed)
            if key!='interval_log10':a.set_yscale('log');a.set_ylabel('Relative RMS')
            else:a.axhline(1,ls='--',color='#444',label='Gate bound');a.set_ylabel('log10(max interval norm)')
            a.set_xticks(range(len(methods)),labels,rotation=20,ha='right');a.set_title(f'{case[0]} · {case[1]}D');a.grid(axis='y',alpha=.2)
            if a is axs.flat[0]:a.legend(frameon=False,fontsize=8)
        fig.suptitle(title,fontsize=15);fig.savefig(OUT/(file+'.png'),dpi=150);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    mlist=['fixed_free','adaptive_free','adaptive_gate','adaptive_gate_budget']
    for a,case in zip(axs,cases[2:]):
        rr=[r for r in M if (r['case'],r['d'])==case];x=np.arange(len(mlist));w=.24
        for i,(metric,lab) in enumerate([('projection_rms_median','Projection'),('recovery_gap_median','Recovery gap'),('relative_rms_median','Total')]):
            y=[next((r[metric] for r in rr if r['method']==m),np.nan) for m in mlist]
            a.bar(x+(i-1)*w,y,w,label=lab,color=colors[i])
        a.set_xticks(x,['Fixed','Adaptive','Adaptive gate','Gate + guard'],rotation=13,ha='right');a.set_yscale('log');a.set_title(f'F5 · {case[1]}D');a.set_ylabel('Median relative RMS');a.grid(axis='y',alpha=.2)
    axs[0].legend(frameon=False);fig.suptitle('Projection floor versus actual PDE recovery');fig.savefig(OUT/'projection_recovery.png',dpi=150);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    for a,case in zip(axs,cases[2:]):
        rr=[r for r in M+MD if (r['case'],r['d'])==case and (r['method'] in ('adaptive_free','adaptive_gate','fixed_free','petrov_free') or r['method'].startswith('direct_'))]
        for q in rr:
            m=q['method'];x=q['online_seconds_median'];y=q['relative_rms_median']
            a.scatter(x,y,color='#D97734' if m.startswith('direct_') else '#205493')
            a.annotate(m.replace('direct_rqmc_','RQMC ').replace('_',' '),(x,y),xytext=(4,5),textcoords='offset points',fontsize=8)
        a.set_xscale('log');a.set_yscale('log');a.set_xlabel('Online seconds per identical batch');a.set_ylabel('Relative RMS');a.set_title(f'F5 · {case[1]}D');a.grid(alpha=.2)
    fig.suptitle('Online cost versus accuracy — setup charged separately in CSV');fig.savefig(OUT/'online_cost.png',dpi=150);plt.close(fig)
    if K:
        fig,axs=plt.subplots(1,3,figsize=(13,4.5),layout='constrained')
        km=['adaptive_free','adaptive_gate','transport_free','transport_gate']
        kl=['Adaptive','Adaptive gate','Transport test','Transport + gate']
        for ax,key,lab in zip(axs,['relative_rms','narrow_relative_rms','interval_log10'],['Target-law relative RMS','Narrow-law relative RMS','log10 max interval norm']):
            for seed,cl in zip(sorted({r['seed'] for r in K},key=int),colors):
                vals=[next(f(r,key) for r in K if r['seed']==seed and r['method']==m) for m in km]
                ax.plot(range(len(km)),vals,marker='o',color=cl,label=seed)
            if key!='interval_log10':ax.set_yscale('log')
            else:ax.axhline(1,ls='--',color='#444',label='Gate bound')
            ax.set_xticks(range(len(km)),kl,rotation=17,ha='right');ax.set_ylabel(lab);ax.grid(axis='y',alpha=.2)
        axs[0].legend(frameon=False,fontsize=9);fig.suptitle('Fresh F5 100D confirmation · same adaptive basis, different residual test law',fontsize=14);fig.savefig(OUT/'confirmation.png',dpi=150);plt.close(fig)
    print('summaries primary, followup, regression, causal, confirmation, Greek:',len(R),len(E),len(RG),len(C),len(K),len(greeks),flush=True)
if __name__=='__main__':main()
