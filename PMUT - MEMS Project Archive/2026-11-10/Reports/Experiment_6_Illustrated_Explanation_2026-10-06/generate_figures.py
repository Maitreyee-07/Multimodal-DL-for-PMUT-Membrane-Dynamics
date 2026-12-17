from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
RUN=ROOT/'Experiment_6/Output/all_modes_full_seed29'
DATA=ROOT/'Experiment_6/Data/phase_only_registered_v1'
ASSETS=HERE/'assets'
ASSETS.mkdir(exist_ok=True)
M=json.loads((RUN/'metrics.json').read_text())
B=json.loads((RUN/'baselines/metrics.json').read_text())
HIST=json.loads((RUN/'training_history.json').read_text())
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
# A fixed pixel and saved harmonic maps make the mathematical explanation concrete.
with np.load(DATA/'M3_10V_phase_h3_stride8.npz',allow_pickle=False) as z:
    coef=z['coefficients'];theta=z['phase_positions_rad'];cycle=z['cycle'];dc=z['dc']
fig,ax=plt.subplots(2,3,figsize=(9.3,5.0),layout='constrained')
vmax=float(np.max(np.abs(coef)))
for a,values,name in zip(ax.flat,coef,['C1','S1','C2','S2','C3','S3']):
    im=a.imshow(values,cmap='RdBu_r',vmin=-vmax,vmax=vmax);a.set_title(name);a.set_xticks([0,50,99]);a.set_yticks([0,50,99])
fig.colorbar(im,ax=ax,shrink=.85,label='Coefficient amplitude (rad)')
fig.savefig(ASSETS/'harmonic_maps.png',dpi=190);plt.close(fig)
terms=np.stack([coef[2*k,50,50]*np.cos((k+1)*theta)+coef[2*k+1,50,50]*np.sin((k+1)*theta) for k in range(3)])
fig,ax=plt.subplots(figsize=(9.3,2.7),layout='constrained')
for k in range(3):ax.plot(theta*180/np.pi,terms[k],label=f'Harmonic {k+1}',lw=1.5,alpha=.75)
ax.plot(theta*180/np.pi,terms.sum(0),color='black',lw=2.1,label='Sum of three harmonics')
ax.set(xlabel='Vibration-cycle angle (degrees)',ylabel='Dynamic phase (rad)',xlim=(0,360));ax.legend(ncol=2,fontsize=8);ax.grid(alpha=.2)
fig.savefig(ASSETS/'harmonic_trace.png',dpi=190);plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(9.3,3.1),layout='constrained')
for i,stage in enumerate(['stage1','stage2']):
    hist=HIST[stage];ax=axes[i]
    ax.plot([r['epoch'] for r in hist],[r['train_total'] for r in hist],label='Training',color='#246B93')
    ax.plot([r['epoch'] for r in hist],[r['validation_total'] for r in hist],label='Validation',color='#B16C15')
    best=M['training'][stage+'_best_epoch'];ax.axvline(best,ls='--',color='#5B6369',label=f'Selected epoch {best}')
    ax.set(xlabel='Epoch',ylabel='Composite loss',title=f'Stage {i+1}');ax.legend(fontsize=8);ax.grid(alpha=.2)
fig.savefig(ASSETS/'training_curves.png',dpi=190);plt.close(fig)
baseline_labels=['Voltage/frequency ridge','Electrical-magnitude template','Voltage-scaled template','Two-stage neural model','Electrical-summary ridge']
baseline_keys=['voltage_frequency','electrical_template','voltage_template',None,'summaries']
vals=[(M if k is None else B[k])['aggregate_metrics']['test']['measured_dynamic_circular_rmse_rad'] for k in baseline_keys]
fig,ax=plt.subplots(figsize=(9.3,3.1),layout='constrained')
bars=ax.barh(baseline_labels,vals,color=['#748C9A','#748C9A','#748C9A','#246B93','#748C9A']);ax.invert_yaxis()
ax.bar_label(bars,fmt='%.4f',padding=4);ax.set(xlabel='Pooled test circular RMSE (rad); lower is better',xlim=(0,1.06));ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
fig.savefig(ASSETS/'baseline_comparison.png',dpi=190);plt.close(fig)
# The stored retrospective selected angle is used explicitly and labelled.
fig,axes=plt.subplots(2,3,figsize=(9.3,6.2),layout='constrained')
for row,cid in enumerate(['M1_10V','M3_10V']):
    with np.load(RUN/'predictions'/f'{cid}_prediction.npz',allow_pickle=False) as z:
        idx=int(z['selected_phase_index']);angle=float(z['phase_positions_rad'][idx]*180/np.pi)
        target=z['measured_dynamic_cycle'][idx];pred=z['predicted_dynamic_cycle'][idx]
        arrs=[target,np.angle(np.exp(1j*pred)),np.angle(np.exp(1j*(pred-target)))]
    for col,(arr,title) in enumerate(zip(arrs,['Measured dynamic phase','Predicted dynamic phase','Circular prediction error'])):
        im=axes[row,col].imshow(arr,cmap='RdBu_r',vmin=-np.pi,vmax=np.pi)
        axes[row,col].set_title(f'{cid}  |  {title}',fontsize=9)
        axes[row,col].set_xticks([0,50,99]);axes[row,col].set_yticks([0,50,99])
        axes[row,col].set_xlabel(f'x pixel; angle {angle:.1f}°',fontsize=8)
        if col==0:axes[row,col].set_ylabel('y pixel')
fig.colorbar(im,ax=axes,shrink=.8,label='Wrapped phase or circular error (rad)')
fig.savefig(ASSETS/'phase_examples.png',dpi=190);plt.close(fig)

