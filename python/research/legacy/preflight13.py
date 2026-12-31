"""Exploratory reference-blind preflight policy derived from the Stage 13
failure analysis. Not a predeclared primary result or a stability theorem.
Uses graph calibration and exact sampled free slab maps, no source/price
labels. Replay on frozen trials, report conservative sequential fit cost."""
from pathlib import Path
import csv,math
import numpy as np
from run_stage6 import write_csv
ROOT=Path('stage13_results')
def read(p):return list(csv.DictReader(open(p)))
def main():
    out=ROOT/'summary';out.mkdir(exist_ok=True)
    prop=read(ROOT/'propagation/records.csv')
    rows=[];checks=[]
    order=['uniform','fixed','adaptive','post_screen','screened']
    for path in sorted((ROOT/'main').glob('*_records.csv')):
        stem=path.name.removesuffix('_records.csv');case,d,seed=stem.split('_');d=int(d[1:]);seed=int(seed)
        main=read(path);postpath=ROOT/'post_screen'/path.name;post=read(postpath) if postpath.exists() else []
        gg=read(path.with_name(stem+'_graph.csv'))
        if post:gg+= [dict(r,design='post_screen') for r in read(ROOT/'post_screen'/(stem+'_graph.csv'))]
        costs=0.;chosen=None
        # Fixed, transparent risk caps; designed after discovering numerical
        # failure, so independent future-seed validation is needed.
        for name in order:
            r=next((r for r in main+post if r['method']==name+'_free'),None)
            if r is None:continue
            p=next(r0 for r0 in prop if r0['case']==case and int(r0['d'])==d and int(r0['seed'])==seed and r0['design']==name)
            cap=max(float(g['spectral_ratio']) for g in gg if g['design']==name and g['law'].startswith('cal_'))
            logamp=float(p['max_prefix_log10_norm']);step=float(p['max_step_norm'])
            acceptable=cap<=8 and logamp<=2 and step<=10
            costs+=float(r['offline_seconds'])
            checks.append(dict(case=case,d=d,seed=seed,design=name,graph_cap=cap,log10_prefix_amp=logamp,step_norm=step,accepted=int(acceptable)))
            if acceptable:chosen=r;break
        # Source/true price labels read only for retrospective scoring after
        # the choice was made. Costs sum full rejected fits as an intentionally
        # pessimistic upper-cost accounting; preflight could reject before source.
        if chosen is None:
            rows.append(dict(case=case,d=d,seed=seed,method='flag_no_candidate',conservative_offline_seconds=costs));continue
        rows.append(dict(case=case,d=d,seed=seed,method=chosen['method'],conservative_offline_seconds=costs,online_seconds=chosen['online_seconds'],
                         relative_rms=chosen['relative_rms'],narrow_relative_rms=chosen['narrow_relative_rms'],reference_uncertainty=chosen['reference_uncertainty']))
    write_csv(out/'preflight_selection.csv',rows);write_csv(out/'preflight_checks.csv',checks)
    print('preflight selection',len(rows),'trials')
if __name__=='__main__':main()
