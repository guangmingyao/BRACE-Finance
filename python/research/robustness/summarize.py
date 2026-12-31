"""Aggregate the predeclared three-seed cohorts, preserving every trial."""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from run_robustness import CONFIGS,SEEDS
def summary(records):
    rows=[]
    for name in CONFIGS:
        for seed in SEEDS:
            df=pd.read_csv(records/f'{name}_{seed}_records.csv')
            assert len(df)==1 and df.config.iloc[0]==name and int(df.seed.iloc[0])==seed
            rows.append(df)
    all_rows=pd.concat(rows,ignore_index=True)
    output=[]
    for name,group in all_rows.groupby('config',sort=False):
        assert len(group)==3
        K,scale,rho=CONFIGS[name]
        np.testing.assert_allclose(group[['strike','vol_scale','correlation']].values,np.tile([K,scale,rho],(3,1)))
        output.append(dict(case='F3',d=8,config=name,strike=K,vol_scale=scale,correlation=rho,n=len(group),
                           rank_min=group['rank'].min(),rank_max=group['rank'].max(),
                           **{k+'_median':group[k].median() for k in ('relative_rms','projection_rms','recovery_gap','narrow_relative_rms','reference_uncertainty','sampled_residual','max_abs_price_error')},
                           relative_rms_max=group.relative_rms.max(),narrow_relative_rms_max=group.narrow_relative_rms.max(),
                           reference_uncertainty_max=group.reference_uncertainty.max()))
    return all_rows,pd.DataFrame(output)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--records',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    all_rows,sm=summary(a.records)
    all_rows.to_csv(a.out/'robustness_trials.csv',index=False)
    sm.to_csv(a.out/'robustness_summary.csv',index=False)
    print(sm.to_string(index=False))
if __name__=='__main__':main()
