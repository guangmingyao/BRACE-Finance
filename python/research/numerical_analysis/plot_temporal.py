"""Regenerate the manuscript-ready fixed-space temporal refinement plot."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
root=Path(__file__).resolve().parent
fig,axs=plt.subplots(1,2,figsize=(8.8,4.1),sharey=True)
for ax,folder,label in zip(axs,['temporal','temporal_sequential'],['(a) Global recovery','(b) Sequential recovery']):
    rows=list(csv.DictReader((root/folder/'temporal_diagnostic.csv').open()))
    for p,marker,color in [(1,'o','#1f77b4'),(3,'s','#d95f02'),(6,'^','#2a9d65')]:
        q=[r for r in rows if int(r['degree'])==p]
        ax.loglog([int(r['slabs']) for r in q],[float(r['temporal_difference']) for r in q],marker=marker,color=color,linewidth=1.6,markersize=5,label=f'$p={p}$')
    ax.axhline(float(rows[0]['fine_reference_change']),linestyle=':',color='0.4',label='Fine-grid difference')
    ax.set_xticks([15,30,60,120],labels=['15','30','60','120'])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set(xlabel='Number of graded slabs',title=label)
    ax.grid(True,which='major',alpha=.25)
axs[0].set_ylabel('Relative temporal difference')
handles,labels=axs[0].get_legend_handles_labels()
fig.legend(handles,labels,loc='lower center',ncol=4,fontsize=9,frameon=False)
fig.subplots_adjust(bottom=.20,top=.89,wspace=.08,left=.11,right=.98)
fig.savefig(root/'F1_temporal_refinement.pdf',bbox_inches='tight')
fig.savefig(root/'F1_temporal_refinement.png',dpi=180,bbox_inches='tight')
