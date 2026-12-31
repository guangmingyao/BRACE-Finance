"""Rebuild the same-objective diagnostic from regenerated Stage18 records."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1]
M={'F1':'F1','F2':'F2','F3':'F3','F4':'F5','F5':'F4'}
files=sorted((R/'research/legacy/stage18_results/records').glob('*_records.csv'))
df=pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
if len(df)!=90: raise RuntimeError('Stage18 replay is incomplete: expected 90 trajectories')
df['case']=df['case'].map(M)
fix=df[df.design=='fixed'].pivot(index=['case','d','seed','slabs'],columns='solver',values=['sampled_residual','relative_rms']).reset_index()
fig,ax=plt.subplots(figsize=(6.6,3.8),layout='constrained')
for (case,d),g in fix.groupby(['case','d']):
    ax.scatter(g[('sampled_residual','global')]/g[('sampled_residual','march')],g[('relative_rms','global')]/g[('relative_rms','march')],s=37,alpha=.75,label=f'{case}, {d}D')
ax.axhline(1,c='.4',ls='--');ax.axvline(1,c='.4',ls='--')
ax.set(xscale='log',yscale='log',xlabel='Global / sequential sampled residual RMS',ylabel='Global / sequential pricing RMS',title='Same-space, same-mesh paired controls')
ax.grid(alpha=.2);ax.legend(fontsize=8,ncol=2)
fig.savefig(R/'paper/figures/objective18.pdf')
print('Rebuilt objective18.pdf using manuscript case IDs.')
