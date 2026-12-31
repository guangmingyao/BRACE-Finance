from pathlib import Path
import pandas as pd, numpy as np
ROOT=Path(__file__).parent
P=ROOT/'paper'; Z=pd.concat([pd.read_csv(f) for f in sorted((ROOT/'results').glob('F*.csv'))],ignore_index=True)
methods=['BRACE_fixed','BRACE_transport','Hermite_p3','Hermite_p4','Hermite_p5','conditional_12','conditional_14']
names=['BRACE fixed','BRACE transported','Hermite degree 3','Hermite degree 4','Hermite degree 5',r'Conditional $2^{12}\times4$',r'Conditional $2^{14}\times4$']
def sci(x):
    if x==0: return '$0$'
    a,b=f'{x:.2e}'.split('e');return '$'+a+r'\times10^{'+str(int(b))+'}$'
def fmt(x): return f'{x:.3f}'
for c in ('F3','F5'):
    z=Z[(Z.case==c)&(Z.d==8)]
    table=[]
    for m,name in zip(methods,names):
        d=z[z.method==m]; assert len(d)==3
        table.append(' & '.join([name,str(int(d['rank'].median())) if d['rank'].max() else '--',sci(d.rel_rms.median()),sci(d.rel_rms.max()),sci(d.trace_rms.median()),fmt(d.offline_s.median()),fmt(d.total_s.median())])+r' \\')
    text=r'''\paragraph{Independent polynomial PDE comparison}
\begin{table}[!htbp]\centering\footnotesize
\caption{'''+c+r''' in 8D, three new seeds, 64 states and five positive times. Median and worst relative price RMS, median maturity RMS, and median wall times (s). Rank is the number of fitted spatial directions. Reference uncertainty median '''+sci(z.ref_uncertainty.median())+r'''.}
\label{tab:poly_'''+c+r'''}
\maxwidthtable{\begin{tabular}{@{}lccccrr@{}}\toprule
Method & Rank & Price med. & Price worst & Maturity med. & Setup & Total\\
\midrule
'''+ '\n'.join(table)+r'''
\bottomrule\end{tabular}}
\end{table}
'''
    if c=='F3':
        text+=r'''At comparable setup cost, the payoff-adapted BRACE space gives substantially smaller pricing errors than the globally fitted degree-five polynomial. Polynomial errors decrease from degree three to degree four, with only modest additional improvement at degree five; its maturity mismatch explains a difficulty independent of time integration. Both PDE solvers produce continuous reusable surfaces. The conditioned integrator is faster and more accurate than the two fitted approaches for this particular initial price-only batch. This tests a modest polynomial alternative, not the published sparse wavelet method.
'''
    else:
        text+=r'''The signed spread exhibits even larger polynomial payoff-projection and pricing errors, despite exact polynomial-space time evolution. The transported BRACE fit gives a median ordinary price RMS of approximately $1.49\times10^{-4}$, whereas degree five gives $1.32\times10^{-1}$. Conditional RQMC gives the best one-batch price accuracy. This does not imply superiority to polynomial methods with adaptive or kink-enriched spaces.
'''
    (P/('new_'+c+'.tex')).write_text(text)
z=Z[Z.d==100]
table=[]
for m,name in [(methods[i],names[i]) for i in (0,1,5,6)]:
    d=z[z.method==m]; vals=[d[d.batches==b] for b in (1,2,3)]
    assert all(len(v)==3 for v in vals)
    table.append(' & '.join([name,fmt(vals[0].offline_s.median())]+[fmt(v.total_s.median()) for v in vals]+[sci(vals[-1].rel_rms.median()),sci(vals[-1].rel_rms.max())])+r' \\')
text=r'''
\paragraph{Measured reuse over independent query batches}
\begin{table}[!htbp]\centering\footnotesize
\caption{100D spread, new three-seed repeated workload. Cumulative median wall times (s) for one, two and three 32-state batches; median and worst relative RMS over 96 states at five times after the third batch. Reference uncertainty median '''+sci(z[z.batches==3].ref_uncertainty.median())+r'''.}
\label{tab:reuse22}
\maxwidthtable{\begin{tabular}{@{}lrrrrcc@{}}\toprule
Method & Setup & Batch 1 & Batches 1--2 & Batches 1--3 & RMS med. & RMS worst\\
\midrule
'''+ '\n'.join(table)+r'''
\bottomrule\end{tabular}}
\end{table}
Measured reuse gives a different cost comparison from a one-batch timing. Transported BRACE takes 2.59 s for 480 prices over three batches versus 4.91 s for the high-budget conditioned integrator, which nevertheless has a somewhat smaller median and worst pricing discrepancy. The smaller conditional budget is faster (1.24 s) and gives a slightly larger median and roughly twice the observed worst error. The reference uncertainty is material relative to the differences. Fixed marching has a substantially worse outlying seed (ordinary RMS $1.66\times10^{-2}$ across all batches), while transport limits the observed worst to $7.57\times10^{-4}$. This supports reuse at a fixed model and payoff; it is neither a matched-tolerance speedup guarantee nor evidence about calibration or repeated Greek workloads. All cumulative errors are recomputed on concatenated query states rather than averaged across batches.
'''
with (P/'new_F5.tex').open('a') as f:f.write(text)
Z.to_csv(ROOT/'results'/'all_metrics.csv',index=False)
print('Generated tables from',len(Z),'per-seed records')
# Measured reuse, not projected break-even. Each thin line is a seed.
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
fig,axs=plt.subplots(1,2,figsize=(9.2,3.15),layout='constrained')
cols=['#565d77','#007c91','#d18e28','#9b4b73']
pretty=['BRACE fixed','BRACE transport','Conditional 2¹² × 4','Conditional 2¹⁴ × 4']
for m,lab,co in zip([methods[i] for i in (0,1,5,6)],pretty,cols):
 q=z[z.method==m]
 for seed,g in q.groupby('seed'):
  g=g.sort_values('batches');axs[0].plot(g.batches,g.total_s,color=co,alpha=.23,linewidth=1)
 med=q.groupby('batches').total_s.median()
 axs[0].plot(med.index,med.values,'o-',color=co,label=lab,lw=2)
 r=q[q.batches==3].rel_rms.to_numpy()
 j=pretty.index(lab)
 axs[1].scatter(np.full(len(r),j)+np.linspace(-.07,.07,len(r)),r,c=co,s=28,alpha=.8)
 axs[1].scatter([j],[np.median(r)],s=70,marker='_',color='black',linewidth=2)
axs[0].set(xlabel='Number of 32-state query batches',ylabel='Cumulative wall time (s)',xticks=[1,2,3],title='Measured cost (all prices)')
axs[0].legend(loc='upper left',fontsize=8,frameon=False)
axs[1].set(yscale='log',ylabel='Relative price RMS after 3 batches',xticks=range(4),xticklabels=['Fixed','Transport','Cond. 2¹²','Cond. 2¹⁴'],title='Three independent seeds')
axs[1].axhline(z[z.batches==3].ref_uncertainty.median(),ls='--',lw=1,color='gray',label='Median reference uncertainty')
axs[1].legend(fontsize=8,frameon=False,loc='upper right');axs[1].grid(axis='y',alpha=.18)
fig.savefig(P/'figures'/'reuse22.pdf',bbox_inches='tight');plt.close(fig)
with (P/'new_F5.tex').open('a') as f:
 f.write(r'''\begin{figure}[!htbp]\centering
\includegraphics[width=.92\textwidth]{figures/reuse22.pdf}
\caption{Measured cumulative pricing time on three successive independent state batches (thin lines: seeds; thick: medians) and relative RMS across all 480 prices per seed (points: seeds; bars: medians). Dashed line denotes median independent reference uncertainty, not a certified error bound.}
\label{fig:reuse22}
\end{figure}
''')
