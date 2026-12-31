"""Generate a compact manuscript table from the complete robustness summary."""
import argparse
from pathlib import Path
import pandas as pd
def sci(x):
    a,b=f'{x:.2e}'.split('e')
    return rf'${a}\times10^{{{int(b)}}}$'
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('summary',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();d=pd.read_csv(a.summary)
    assert len(d)==7 and (d.n==3).all()
    labels={
        'baseline':r'Baseline',
        'strike_low':r'$K=0.8$',
        'strike_high':r'$K=1.2$',
        'vol_low':r'$0.75\sigma_i$',
        'vol_high':r'$1.25\sigma_i$',
        'corr_low':r'$\rho_{ij}=0.10\ (i\ne j)$',
        'corr_high':r'$\rho_{ij}=0.70\ (i\ne j)$',
    }
    out=[r'\paragraph{Sensitivity to financial parameters.}',
         r'To assess the effects of varying the financial model, we consider six variants of the eight-dimensional arithmetic basket. Starting from the baseline model, we change the normalized strike, multiply all volatilities by a common factor, or change the common off-diagonal correlation, one parameter at a time. The reduced spatial space and temporal coefficients are reconstructed independently for each model, with all numerical parameters held fixed. The three validation seeds are used in each configuration.',
         r'\begin{table}[!htbp]',r'\centering',r'\footnotesize',
         r'\caption{Financial-parameter sensitivity of F3 in 8D for three matched seeds per configuration. Errors are relative RMS values; projection, recovery and reference uncertainty are medians. Only the stated parameter is varied from the baseline.}',
         r'\label{tab:f3_financial_robustness}',
         r'\begin{tabular}{@{}lccccc@{}}',r'\toprule',
         r'Variation & Median price & Worst price & Projection & Recovery & Ref. uncert.\\',r'\midrule']
    for row in d.to_dict('records'):
        out.append(' & '.join([labels[row['config']]]+[sci(row[x]) for x in ('relative_rms_median','relative_rms_max','projection_rms_median','recovery_gap_median','reference_uncertainty_median')])+r' \\')
    out += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
    a.output.write_text('\n'.join(out)+'\n')
if __name__=='__main__':main()
