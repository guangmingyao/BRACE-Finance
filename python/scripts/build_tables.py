"""Export archival and replayed tables with current manuscript case numbering."""
from pathlib import Path
import re
import pandas as pd
import numpy as np
R=Path(__file__).resolve().parents[1]
L=R/'research/legacy'
P=R/'paper/legacy_table_fragments'
N={'F1':'F1_single_asset_call','F2':'F2_geometric_basket','F3':'F3_arithmetic_basket','F4':'F4_signed_spread','F5':'F5_maximum_call'}
M={'F1':'F1','F2':'F2','F3':'F3','F4':'F5','F5':'F4'}
def read(file):return pd.read_csv(file)
def collect(files):
    return pd.concat([read(p) for p in sorted(files) if p.stat().st_size>10],ignore_index=True)
def export(df,name,origin):
    if df.empty:return
    df=df.copy()
    df.insert(0,'legacy_case',df['case'])
    df['case']=df['case'].map(M)
    df.insert(2,'source',origin)
    for case,sub in df.groupby('case'):
        out=R/'examples'/N[case]/'results';out.mkdir(parents=True,exist_ok=True)
        sub.to_csv(out/(name+'.csv'),index=False)
def published_tex(name,columns,addcase=None):
    rows=[]
    for line in (P/(name+'.tex')).read_text().splitlines():
        if not line.strip() or line.startswith('%'):continue
        vals=[v.strip() for v in line.rstrip('\\ ').split('&')]
        if addcase:
            c,d=addcase; vals=[c,d]+vals
        else:
            c,d=re.fullmatch(r'(F\d), (\d+)D',vals[0]).groups();vals=[c,d]+vals[1:]
        row={}
        for k,v in zip(columns,vals,strict=True):
            v=str(v)
            if v.startswith('Cond. RQMC'):
                power=re.search(r'2\^\{(\d+)\}',v).group(1)
                row[k]=f'Conditional RQMC 2^{power} x 4';continue
            v=v.strip('$').replace(r'\times10^{','e').replace('}','')
            try:row[k]=float(v) if '.' in v or 'e' in v else int(v)
            except ValueError:row[k]=v
        rows.append(row)
    return pd.DataFrame(rows)
def main():
    a=L/'stage15_results/summary';b=L/'stage17_results';c=R/'research/validation/stage20_results';e=R/'research/comparisons/results';s=L/'stage18_results/records'
    for k,n in [('all_fits','ablation_trials'),('medians','ablation_summary'),('paired','paired_trials'),('paired_medians','paired_summary'),('greek_medians','greek_summary'),('direct_medians','early_direct_comparison'),('fresh_cost_pairs','early_cost_pairs')]:
        f=read(a/(k+'.csv'))
        if 'case' in f:export(f,n,'archived_stage15')
    export(read(L/'stage15_results/greeks/records.csv'),'greek_trials','archived_stage15')
    export(collect((b/'records').glob('*.csv')),'resolution_trials','archived_stage17')
    for k,n in [('resolution_summary','resolution_summary'),('competition_summary','serial_cost_summary'),('stability','homogeneous_propagation')]:
        export(read(b/(k+'.csv')),n,'archived_stage17')
    export(collect((b/'competition').glob('*.csv')),'serial_cost_trials','archived_stage17')
    export(read(c/'all_new_records.csv'),'independent_validation_trials','archived_stage20')
    export(read(c/'new_summary.csv'),'independent_validation_summary','archived_stage20')
    df=read(e/'all_metrics.csv');export(df,'comparison_trials','archived_stage22')
    cols=['rel_rms','ref_uncertainty','trace_rms','offline_s','online_cumulative_s','total_s']
    sm=df.groupby(['case','d','method','batches','states','rank'])[cols].agg(['median','max']).reset_index()
    sm.columns=['_'.join(filter(None,x)) for x in sm.columns]
    export(sm,'comparison_summary','archived_stage22')
    if list(s.glob('*_records.csv')):
        export(collect(s.glob('*_records.csv')),'stability_replay_trials','regenerated_stage18_not_historical_timings')
        export(collect(s.glob('*_diagnostics.csv')),'stability_replay_gains','regenerated_stage18')
    serial=L/'stage18_results/serial'
    if len(list(serial.glob('*.csv')))==6:
        ser=collect(serial.glob('*.csv'))
        export(ser,'serial_replay_trials','regenerated_stage18_new_machine_timings')
        keys=['relative_rms','offline_seconds','online_seconds','total_seconds','reference_uncertainty']
        agg=ser.groupby(['case','d','method'])[keys].agg(['median','max']).reset_index()
        agg.columns=['_'.join(filter(None,x)) for x in agg.columns]
        export(agg,'serial_replay_summary','regenerated_stage18_new_machine_timings')
    export(published_tex('regression18',['case','d','n','march60','global60','projection','march_recovery','global_recovery']),'published_recovery_comparison','archived_stage18_rounded_table')
    export(published_tex('seeds18',['case','d','seed','march30','march60','march120','global30','global60','global120','transport60','transport120'],('F5',100)),'published_six_seed_errors','archived_stage18_rounded_table')
    # Column labels of the following snapshots match the historical table headers;
    # retain the original published TeX alongside for context and exact rounding.
    export(published_tex('f5_100_18',['case','d','method','median_rms','worst_rms','median_narrow_rms','median_recovery','median_sampled_residual','median_transported_probe_residual'],('F5',100)),'published_refinement_summary','archived_stage18_rounded_table')
    export(published_tex('gains18',['case','d','method','median_value_log_norm','median_peak_value_prefix_gain','worst_peak_value_prefix_gain','median_peak_value_forcing_gain','worst_peak_value_forcing_gain'],('F5',100)),'published_stability_gains','archived_stage18_rounded_table')
    export(published_tex('near18',['case','d','seed','reference_rms','reference_se_rms','march60_abs_rms','global60_abs_rms','transport60_abs_rms'],('F5',100)),'published_near_maturity','archived_stage18_rounded_table')
    export(published_tex('serial18',['case','d','method','median_rms','worst_rms','offline_seconds','online_seconds','total_seconds'],('F5',100)),'published_serial_cost','archived_stage18_rounded_table')
    print('Exported tables by current manuscript example.')
if __name__=='__main__':main()
