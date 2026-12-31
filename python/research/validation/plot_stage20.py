"""Reconstruct frozen BRACE trajectories on deterministic display slices.
No fit is made on the plotted states. Independent pricing evaluations are
computed only after the predictions have been saved. Figures are not the
random-state RMS evidence. Run with --base <Stage19 directory>.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import argparse,sys,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D
p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--reuse',action='store_true',help='Render previously saved display arrays; no new prices');args=p.parse_args()
base=args.base.resolve();root=Path(__file__).resolve().parent;sys.path.insert(0,str(base));os.chdir(base)
from models import Model
from verify_results11 import raw
from run_stage13 import lift_values
from run_stage17 import graded_mesh
from audit_trajectory10 import eval_trajectory
from references import geometric_call
from collective7 import conditional_collective
from max8 import maximum_local_quadrature
root=Path(__file__).resolve().parent;figdir=root/'stage20_paper'/'figures';out=root/'stage20_results'/'visualization'
out.mkdir(parents=True,exist_ok=True);figdir.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':10,'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6,'figure.dpi':180})
def brace(P,x,t,method='march60',seed=1871):
    with np.load(base/'stage18_results'/'records'/f'{P.case}_d{P.d}_{seed}_fit.npz') as f:
        z,_=eval_trajectory(graded_mesh(60),f[method+'_trace'],f[method+'_coefficients'],np.asarray(t))
        C,ix=f['C'],f['assets']
        yy=[]
        for start in range(0,len(x),48):
            xx=x[start:start+48];v,_=raw(P,xx,ix);ell=lift_values(P,xx,np.asarray(t))
            yy.append(ell+v@C@z)
    return np.vstack(yy)
def refs(P,x,t,seed=406001):
    if P.case in ('F1','F2'):return geometric_call(P,x,t),np.zeros(len(x))
    if P.case=='F4':
        y=np.concatenate([maximum_local_quadrature(P,x[a:a+48],t,32,96) for a in range(0,len(x),48)])
        coarse=np.concatenate([maximum_local_quadrature(P,x[a:a+48],t,24,96) for a in range(0,len(x),48)])
        return y,abs(y-coarse)
    pairs=[conditional_collective(P,x[a:a+32],t,2**14,8,seed) for a in range(0,len(x),32)]
    return np.concatenate([v[0] for v in pairs]),np.concatenate([v[1] for v in pairs])
summary={}
# F1: exact and fitted space-time surface with selected curves.
P=Model('F1',1);spot=np.linspace(.65,1.5,101);t=np.unique(np.r_[0,np.linspace(.005,1,65),.05,.25,.5]);x=np.log(spot[:,None]);pred=None
if args.reuse:
    with np.load(out/'F1_slice.npz') as f:spot,t,pred,ref=(f[k] for k in ('spot','time','brace','reference'))
    x=np.log(spot[:,None])
else:
    pred=brace(P,x,t)
    np.savez_compressed(out/'F1_prediction.npz',spot=spot,time=t,brace=pred)
    ref=np.column_stack([geometric_call(P,x,s) for s in t])
    np.savez_compressed(out/'F1_slice.npz',spot=spot,time=t,brace=pred,reference=ref)
fig=plt.figure(figsize=(7.6,3.25));fig.subplots_adjust(left=.10,right=.98,bottom=.17,top=.89,wspace=.35)
ax=fig.add_subplot(121,projection='3d')
S,T=np.meshgrid(spot,t,indexing='ij')
surf=ax.plot_surface(S,T,pred,cmap='viridis',linewidth=0,antialiased=True,rstride=3,cstride=3)
ax.plot(spot,np.zeros_like(spot),P.payoff(x),c='black',lw=1.1)
ax.set(xlabel=r'$s_1$',ylabel=r'$\tau$',zlabel=r'$u$',title='(a) BRACE space–time surface')
ax.view_init(26,-125);ax.set_box_aspect((1.25,1,.8));ax.tick_params(labelsize=7,pad=1);ax.xaxis.labelpad=2;ax.yaxis.labelpad=2;ax.zaxis.labelpad=2
ax2=fig.add_subplot(122)
for time,c in zip([.05,.25,1.],['#277da1','#2a9d8f','#d97706']):
    k=np.where(t==time)[0][0];ax2.plot(spot,ref[:,k],color=c,lw=1.7,label=fr'$\tau={time:g}$')
    ax2.plot(spot[::6],pred[::6,k],ls='none',marker='o',mfc='none',mec=c,ms=3.4,markeredgewidth=.75)
ax2.plot(spot,P.payoff(x),'k--',lw=1,label='Payoff')
ax2.set(xlabel=r'Normalized spot $s_1$',ylabel=r'Price $u$',title='(b) Exact curves and BRACE samples')
ax2.legend(fontsize=8,loc='upper left',frameon=False);ax2.grid(alpha=.19)
ax2.text(.98,.04,'Lines: analytical price\nCircles: BRACE',transform=ax2.transAxes,ha='right',va='bottom',fontsize=8)
fig.savefig(figdir/'solution_F1_20.pdf',bbox_inches='tight');plt.close(fig)
summary['F1']={'case':'F1','dimension':1,'method':'march60','seed':1871,'grid_points':len(spot),'time_points':len(t),'max_abs_error':float(np.max(abs(pred-ref)))}
# Four 8D display slices. Grouped coordinates for the weighted baskets
# and spread; individual assets for the max, remaining six fixed at 1.
data={}
for case in ['F2','F3','F5','F4']:
    P=Model(case,8);s=np.linspace(.8,1.55,27) if case=='F4' else np.linspace(.75,1.3,27)
    a,b=np.meshgrid(s,s,indexing='xy');x=np.zeros((a.size,P.d))
    if case=='F4':x[:,0]=np.log(a.ravel());x[:,1]=np.log(b.ravel())
    else:x[:,:4]=np.log(a.ravel())[:,None];x[:,4:]=np.log(b.ravel())[:,None]
    tau=.25
    if args.reuse:
        with np.load(out/f'{case}_slice.npz') as f:
            np.testing.assert_array_equal(x,f['x']);pval=np.c_[f['payoff'],f['brace']];y,e=f['reference'],f['reference_uncertainty']
    else:
        pval=brace(P,x,[0.,tau]);np.testing.assert_allclose(pval[:,0],P.payoff(x),atol=1e-12)
        np.savez_compressed(out/f'{case}_prediction.npz',s=s,x=x,tau=tau,brace=pval[:,1],payoff=pval[:,0])
        y,e=refs(P,x,tau,seed=406001)
        np.savez_compressed(out/f'{case}_slice.npz',s=s,x=x,tau=tau,brace=pval[:,1],reference=y,reference_uncertainty=e,payoff=pval[:,0],exercise=P.intrinsic(x))
    shape=a.shape; data[case]=(a,b,y.reshape(shape),pval[:,1].reshape(shape),(pval[:,1]-y).reshape(shape),P.intrinsic(x).reshape(shape))
    summary[case]={'case':case,'dimension':8,'method':'march60','seed':1871,'tau':tau,'grid_points':a.size,
        'max_abs_error':float(np.max(abs(pval[:,1]-y))),'rms_abs_error':float(np.sqrt(np.mean((pval[:,1]-y)**2))),
        'rms_reference_uncertainty':float(np.sqrt(np.mean(e**2))),'max_reference_uncertainty':float(np.max(e))}
    print(case,summary[case],flush=True)
def figure(cases,name):
    fig,axes=plt.subplots(len(cases),3,figsize=(7.8,2.85*len(cases)),layout='constrained',squeeze=False)
    titles={'F2':'Geometric basket','F3':'Arithmetic basket','F5':'Signed spread','F4':'Maximum call'}
    for r,case in enumerate(cases):
        a,b,y,z,e,g=data[case];lo=min(y.min(),z.min(),0);hi=max(y.max(),z.max());amp=max(abs(e).max(),1e-9)
        vals=np.linspace(lo,hi,18);errlevels=np.linspace(-amp,amp,19)
        for j,arr in enumerate([y,z,e]):
            ax=axes[r,j]
            ph=ax.contourf(a,b,arr,levels=vals if j<2 else errlevels,cmap='viridis' if j<2 else 'RdBu_r',extend='neither')
            ax.contour(a,b,g,levels=[0],colors=['#ffffff' if j<2 else '#252525'],linewidths=.9,linestyles='--')
            if case=='F4':
                ax.plot([a.min(),a.max()],[a.min(),a.max()],color='white' if j<2 else '#252525',lw=.75,ls=':')
            ax.set(aspect='equal',xlabel=r'$s_1$' if case=='F4' else r'$s_A$',ylabel=r'$s_2$' if case=='F4' else r'$s_B$')
            ax.xaxis.set_major_locator(MaxNLocator(4));ax.yaxis.set_major_locator(MaxNLocator(4));ax.tick_params(length=2.4)
            if j==0:ax.set_title('Independent price',loc='center')
            elif j==1:ax.set_title('BRACE price')
            else:ax.set_title('BRACE minus reference')
            cb=fig.colorbar(ph,ax=ax,shrink=.83,pad=.025,ticks=np.linspace(lo,hi,4) if j<2 else [-amp,0,amp])
            cb.ax.tick_params(labelsize=7,length=2);cb.ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v,_:f'{v:.2g}' if j==2 else f'{v:.2f}'))
            if j==2:cb.set_label('Price error',size=8)
    fig.savefig(figdir/name,bbox_inches='tight');plt.close(fig)
for case in ['F2','F3','F5','F4']:figure([case],f'solution_{case}_20.pdf')
(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print('DONE',json.dumps(summary),flush=True)
