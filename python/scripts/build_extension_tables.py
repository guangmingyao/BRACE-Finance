"""Regenerate public extension tables from bundled numerical records."""
from pathlib import Path
import sys,subprocess
import pandas as pd
R=Path(__file__).resolve().parents[1]
N=R/'research/numerical_analysis';B=R/'research/robustness'
def main():
    subprocess.run([sys.executable,str(B/'summarize.py'),'--records',str(B/'records'),'--out',str(B)],check=True)
    dest=R/'examples/F3_arithmetic_basket/results'
    for name,src in [('dimension_validation_summary',N/'validation500/comparison_summary.csv'),('dimension_validation_trials',N/'validation500/comparison_by_seed.csv'),('dimension_scaling_summary',N/'results/scaling_summary.csv'),('dimension_scaling_trials',N/'results/scaling_records.csv')]:
        a=pd.read_csv(src);a.insert(0,'legacy_case','F3');a.insert(1,'case','F3');a.insert(2,'source','independent_validation_8_100_500' if 'validation' in name else 'serial_dimension_scaling');a.to_csv(dest/(name+'.csv'),index=False)
    for name in ('robustness_trials','robustness_summary'):
        a=pd.read_csv(B/(name+'.csv'));a.insert(0,'legacy_case','F3');a.insert(2,'source','matched_f3_financial_parameter_variants');a.to_csv(dest/(name+'.csv'),index=False)
    dest=R/'examples/F1_single_asset_call/results'
    for name in ('temporal','temporal_sequential'):
        a=pd.read_csv(N/name/'temporal_diagnostic.csv');a.insert(0,'legacy_case','F1');a.insert(2,'source','fixed_space_temporal_diagnostic');a.to_csv(dest/(name+'_diagnostic.csv'),index=False)
    # Table-only source; the manuscript explanatory text is separately retained.
    subprocess.run([sys.executable,str(B/'export_manuscript.py'),str(B/'robustness_summary.csv'),str(B/'financial_robustness_table.tex')],check=True)
if __name__=='__main__':main()
