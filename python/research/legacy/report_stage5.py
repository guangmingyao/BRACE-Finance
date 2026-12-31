"""Rebuild the Stage 5 figures and compact tables from recorded studies."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path('results')
def read(folder):return list(csv.DictReader((ROOT/folder/'records.csv').open()))
def table(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def val(row,key):return float(row[key])
def main():
    out=ROOT/'summary';out.mkdir(exist_ok=True)
    core=read('main')+read('max')+read('transport')
    cases=['F1','F2','F3','F4','F5']
    labels=['uniform64','graded32','graded64','interface64','interface_graded64','interface_fixed64','transport64','transport_dyadic36']
    rows=[]
    for c in cases:
        rr={r['label']:r for r in core if r['case']==c}
        a=dict(case=c,d=rr['uniform64']['d'],rank=rr['uniform64']['rank'])
        for k in labels:a[k]=val(rr[k],'relative_rms')
        a.update(projection=val(rr['uniform64'],'projection_rms'),near_uniform=val(rr['uniform64'],'near_maturity_rms'),near_graded=val(rr['graded64'],'near_maturity_rms'),D=val(rr['transport64'],'domination_constant'))
        rows.append(a)
    table(out/'matched_seed42.csv',rows)
    dy=read('dyadic');dr=[]
    for c in ['F1','F2','F3']:
        row=dict(case=c)
        for k in ('uniform64','dyadic36'):
            rr=[r for r in dy if r['case']==c and r['label']==k]
            for m in ('relative_rms','near_maturity_rms','gamma_rms','near_gamma_rms','recovery_seconds'):
                x=np.array([val(r,m) for r in rr]);row[k+'_'+m]=np.median(x)
        dr.append(row)
    table(out/'dyadic_medians.csv',dr)
    pos=read('positivity_repair');pr=[]
    for c in ['F1','F3','F5']:
        rr={r['label']:r for r in pos if r['case']==c};row=dict(case=c)
        for k in ('uniform64','positive64'):
            for m in ('relative_rms','negative_fraction','min_normalized','sampled_constraint_violation','recovery_seconds'):
                row[k+'_'+m]=val(rr[k],m)
        pr.append(row)
    table(out/'positivity.csv',pr)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    colors=['#34495e','#087e8b','#cf8a21','#a45776']
    fig,ax=plt.subplots(1,2,figsize=(10.5,4.2),layout='constrained')
    x=np.arange(5)
    for j,(key,name) in enumerate([('uniform64','Uniform, 64'),('graded64','Graded, 64'),('interface64','Interface, 64'),('transport64','Transported, 64')]):
        ax[0].bar(x+(j-1.5)*.19,[r[key] for r in rows],.18,label=name,color=colors[j])
    ax[0].set(yscale='log',xticks=x,xticklabels=cases,ylabel='Relative price RMS',title='(a) Matched recovery study (seed 42)')
    ax[0].legend(fontsize=8,loc='upper left')
    for j,(key,name) in enumerate([('uniform64','Uniform, 64'),('graded64','Graded, 64'),('projection','Value projection')]):
        ax[1].bar(x+(j-1)*.24,[r[key] for r in rows],.23,label=name,color=colors[j])
    ax[1].set(yscale='log',xticks=x,xticklabels=cases,title='(b) Spatial approximation diagnostic',ylabel='Relative price RMS')
    ax[1].legend(fontsize=8)
    for a in ax:a.grid(axis='y',alpha=.18)
    fig.savefig(out/'matched_study.pdf');fig.savefig(out/'matched_study.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(10.5,4.1),layout='constrained')
    x=np.arange(2)
    for j,k in enumerate(['uniform64','dyadic36']):
        ax[0].bar(x+(j-.5)*.32,[r[k+'_gamma_rms'] for r in dr[:2]],.3,label=k,color=colors[j])
    ax[0].set(yscale='log',xticks=x,xticklabels=['F1','F2'],ylabel='Relative Gamma RMS',title='(a) Gamma, three-seed medians')
    ax[0].set_ylim(3e-4,.16);ax[0].legend(loc='upper center',ncol=2,fontsize=9)
    x=np.arange(3)
    for j,k in enumerate(['uniform64','positive64']):
        ax[1].bar(x+(j-.5)*.32,[100*r[k+'_negative_fraction'] for r in pr],.3,label=k,color=colors[j])
    ax[1].set(xticks=x,xticklabels=['F1','F3','F5'],ylabel='Negative validation prices (%)',title='(b) Sampled positivity (seed 42)')
    ax[1].legend()
    for a in ax:a.grid(axis='y',alpha=.18)
    fig.savefig(out/'stability_greeks.pdf');fig.savefig(out/'stability_greeks.png',dpi=170);plt.close(fig)
if __name__=='__main__':main()
