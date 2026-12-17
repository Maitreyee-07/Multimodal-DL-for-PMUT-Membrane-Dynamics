"""Build Paper 3 from saved evidence, with no fitting, training or model inference."""
from pathlib import Path
import csv, hashlib, json, re, textwrap
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from figure_style import apply_style, save, SINGLE, DOUBLE, MODE_COLORS, MODEL_COLORS

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent.parent
RUN=ROOT/'Experiment_6/Output/all_modes_full_seed29'
FIG=HERE/'figures'; FIG.mkdir(exist_ok=True)
apply_style()
e6=json.loads((RUN/'metrics.json').read_text())
e5=json.loads((ROOT/'Experiment_5/Output/idea_pipeline/phase_prototype_v3/metrics.json').read_text())
provenance=json.loads((RUN/'provenance.json').read_text())
history=json.loads((RUN/'training_history.json').read_text())
def csv_rows(path):
    with (ROOT/path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
e3=csv_rows('Experiment_3/results/extrapolation_metrics.csv')
stats=csv_rows('Experiment_3/results/aggregated_statistics.csv')
e4v=csv_rows('Experiment_4/results/test4_voltage_estimation_metrics.csv')
e4f=csv_rows('Experiment_4/results/test5_forecasting_metrics.csv')

def box(ax,xy,w,h,label,color='#EDF3F8',fontsize=12):
    x,y=xy
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.008,rounding_size=0.018',
                              lw=1.1,facecolor=color,edgecolor='#455461'))
    ax.text(x+w/2,y+h/2,label,ha='center',va='center',fontsize=fontsize,fontweight='bold')
def arrow(ax,a,b,color='#334155',style='-'):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=15,lw=1.7,color=color,linestyle=style))
def canvas(size=DOUBLE):
    f,ax=plt.subplots(figsize=size);ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off');return f,ax
def panel(ax,label):ax.text(-.03,1.03,label,transform=ax.transAxes,fontsize=16,fontweight='bold')

# Fig.1: schematic of the implemented model, not experimental imagery.
f,ax=canvas()
ax.text(.01,.96,'A  Training: paired electrical and optical conditions',fontsize=16)
box(ax,(.02,.74),.22,.12,'X/Y sweep +\n11 scalar fields')
box(ax,(.34,.74),.25,.12,'Electrical encoder\nlatent dimension 48')
box(ax,(.70,.74),.26,.12,'Stage 2 decoder\n6 coefficient maps')
arrow(ax,(.25,.80),(.33,.80));arrow(ax,(.60,.80),(.69,.80))
box(ax,(.02,.49),.22,.13,'Measured DHM\ncoefficient targets',color='#F4EEF7')
box(ax,(.34,.49),.25,.13,'Optical encoder\ntraining only',color='#F4EEF7')
box(ax,(.70,.49),.26,.13,'Stage 1 optical decoding\nand reconstruction loss',color='#F4EEF7')
arrow(ax,(.25,.555),(.33,.555));arrow(ax,(.60,.555),(.69,.555))
arrow(ax,(.465,.63),(.465,.73),style='--')
ax.text(.49,.68,'alignment / contrastive terms',fontsize=11,ha='left',va='center')
ax.plot([.01,.99],[.40,.40],color='#AAB4BF',lw=1)
ax.text(.01,.34,'B  Inference: electrical inputs only',fontsize=16)
box(ax,(.02,.12),.22,.13,'New electrical\ncondition')
box(ax,(.34,.12),.25,.13,'Electrical encoder\nand decoder')
box(ax,(.70,.12),.26,.13,'Predicted phase maps\nat known cycle angles')
arrow(ax,(.25,.185),(.33,.185));arrow(ax,(.60,.185),(.69,.185))
ax.text(.50,.025,'Optical targets enter training and scoring; they are not predictor inputs at inference.',
        ha='center',fontsize=11)
save(f,FIG/'architecture')

# Fig.2: target representation and the saved condition partition.
f,ax=canvas()
ax.text(.01,.95,'A  Harmonic coefficients to dynamic phase',fontsize=16)
box(ax,(.02,.70),.27,.14,'Six maps at 100 x 100\nC1, S1, C2, S2, C3, S3')
box(ax,(.40,.70),.24,.14,'Sum cosine / sine\nharmonics k = 1, 2, 3')
box(ax,(.75,.70),.22,.14,'64 phase positions\ndynamic phase (rad)')
arrow(ax,(.30,.77),(.39,.77));arrow(ax,(.65,.77),(.74,.77))
ax.text(.50,.61,'Static DC phase is not predicted. Phase-to-displacement calibration is not assumed.',
        ha='center',fontsize=11)
ax.text(.01,.51,'B  Experiment 6: whole conditions, all five known modes',fontsize=16)
colors=['#DDEAF4']*8+['#F6DCA5','#BBDCD0']
for i,mode in enumerate(MODE_COLORS):
    ax.text(.07,.405-i*.055,mode,ha='right',va='center',color=MODE_COLORS[mode])
    for j in range(10):
        ax.add_patch(Rectangle((.10+j*.080,.38-i*.055),.075,.045,facecolor=colors[j],edgecolor='white'))
for j in range(10):ax.text(.1375+j*.080,.46,str(j+1),ha='center',va='center')
ax.text(.50,.08,'Voltage label (V): train 1-8 = 40 conditions; validation 9 = 5; test 10 = 5',ha='center')
ax.text(.50,.025,'All pixels and repeats of each acquisition stay in its condition partition.',ha='center',fontsize=11)
save(f,FIG/'representation_split')

# Fig.3: matched pooled and per-mode scores, read directly from the saved JSON.
kinds=['voltage_frequency','electrical_template','voltage_template','neural','summaries']
labels=['Voltage/frequency ridge','Electrical-magnitude template','Voltage-scaled template','Two-stage neural model','Electrical-summary ridge']
def metric(kind,split):
    return e6['aggregate_metrics'][split] if kind=='neural' else e6['baselines'][kind]['aggregate_metrics'][split]
f,(a,b)=plt.subplots(2,1,figsize=DOUBLE,gridspec_kw={'height_ratios':[1.05,1]},layout='constrained')
y=np.arange(5)
values=[metric(k,'test')['measured_dynamic_circular_rmse_rad'] for k in kinds]
a.barh(y,values,color=[MODEL_COLORS[k] for k in kinds],height=.65,zorder=3)
a.set_yticks(y,labels,fontsize=12);a.invert_yaxis();a.set_xlim(0,1.03)
for yy,v in zip(y,values):a.text(v+.012,yy,f'{v:.4f}',va='center',fontsize=12)
a.set_xlabel('Pooled test circular RMSE (rad)');panel(a,'A')
x=np.arange(5);width=.34
neural=[e6['per_mode_metrics']['test'][m]['measured_dynamic_circular_rmse_rad'] for m in MODE_COLORS]
ridge=[e6['baselines']['voltage_frequency']['per_mode_metrics']['test'][m]['measured_dynamic_circular_rmse_rad'] for m in MODE_COLORS]
b.bar(x-width/2,ridge,width,label='Voltage/frequency ridge',color=MODEL_COLORS['voltage_frequency'],zorder=3)
b.bar(x+width/2,neural,width,label='Two-stage neural model',color=MODEL_COLORS['neural'],zorder=3)
b.set_xticks(x,list(MODE_COLORS));b.set_ylabel('Test circular RMSE (rad)');b.set_ylim(0,1.42)
b.legend(loc='upper center',ncol=2,bbox_to_anchor=(.5,1.1));panel(b,'B')
save(f,FIG/'matched_comparison')

# Figs.4/S4/S5: re-export original saved numerical images with no crop or smoothing.
verified_predictions={}
def maps(modes,name):
    rows=len(modes)
    f=plt.figure(figsize=DOUBLE if rows>1 else SINGLE)
    grid=f.add_gridspec(rows,5,width_ratios=[1,1,.30,1,.30],
                       left=.08,right=.94,top=.92,bottom=.10,wspace=.08,hspace=.40)
    axes=[[f.add_subplot(grid[i,j]) for j in [0,1,3]] for i in range(rows)]
    for i,m in enumerate(modes):
        path=RUN/'predictions'/f'{m}_10V_prediction.npz'
        with np.load(path,allow_pickle=False) as z:
            idx=int(z['selected_phase_index']);mask=z['evaluation_mask'].astype(bool)
            measured=z['measured_dynamic_cycle'];pred=z['predicted_dynamic_cycle']
            residual=np.angle(np.exp(1j*(pred.astype(np.float64)-measured.astype(np.float64))))
            score=float(np.sqrt(np.mean(residual[:,mask]**2)))
            expected=e6['per_mode_metrics']['test'][m]['measured_dynamic_circular_rmse_rad']
            assert np.isclose(score,expected,rtol=1e-6,atol=1e-7),(m,score,expected)
            assert mask.all(), 'Reported scores require all 10,000 grid pixels'
            frames=[np.angle(np.exp(1j*measured[idx])),np.angle(np.exp(1j*pred[idx])),residual[idx]]
            angle=np.degrees(float(z['phase_positions_rad'][idx]))
        for j,(arr,title) in enumerate(zip(frames,['Measured dynamic phase','Predicted dynamic phase','Circular error'])):
            ax=axes[i][j];im=ax.imshow(np.where(mask,arr,np.nan),cmap='twilight' if j<2 else 'coolwarm',
                                    vmin=-np.pi,vmax=np.pi,interpolation='nearest',origin='upper')
            ax.grid(False);ax.set_xticks([0,50,99]);ax.set_yticks([0,50,99]);ax.tick_params(labelsize=10)
            ax.set_title(title,fontsize=12,fontweight='bold')
            ax.text(.01,1.14,f'{chr(65+i*3+j)}',transform=ax.transAxes,fontsize=16)
            if j==0:ax.set_ylabel(f'{m}, 10 V; {angle:.1f} deg\nGrid pixel',fontsize=12)
            if j>0:ax.tick_params(labelleft=False)
            if i==rows-1:ax.set_xlabel('Grid pixel',fontsize=12)
            if j in [1,2]:
                cax=ax.inset_axes([1.04,0,.045,1])
                cb=f.colorbar(im,cax=cax);cb.ax.tick_params(labelsize=10)
                cb.set_ticks([-np.pi,0,np.pi],labels=['-pi','0','pi']);cb.set_label('Phase (rad)' if j==1 else 'Error (rad)',fontsize=12)
        verified_predictions[m]={'whole_cycle_rmse_rad_recomputed':score,'matches_saved_metric':True,'selected_index':idx,'angle_deg':angle}
    save(f,FIG/name)
maps(['M1','M4'],'inference_main')
maps(['M2','M3'],'inference_supp_23')
maps(['M5'],'inference_supp_5')

# Supporting electrical scaling: saved summaries, not a model rerun.
f,axes=plt.subplots(2,1,figsize=DOUBLE,sharex=True,layout='constrained')
sensitivity=[]
for mode,color in MODE_COLORS.items():
    rows=sorted((r for r in stats if r['Mode']==mode),key=lambda r:float(r['Voltage']))
    v=np.array([float(r['Voltage']) for r in rows]);amp=np.array([float(r['Mean_Amplitude_mV']) for r in rows]);ratio=amp/v
    axes[0].plot(v,amp,'o-',label=mode,color=color,markersize=5)
    axes[1].plot(v,ratio/ratio[0],'o-',color=color,markersize=5)
    sensitivity.append((mode,float(ratio.min()),float(ratio.max()),float(100*np.ptp(ratio)/ratio[0])))
axes[0].set_ylabel('Mean receiver amplitude (mV)');axes[0].legend(ncol=5,loc='lower center',bbox_to_anchor=(.5,1.01))
axes[1].set_ylabel('Sensitivity / sensitivity at 1 V');axes[1].set_xlabel('Drive voltage label (V)');axes[1].set_xticks(range(1,11))
panel(axes[0],'A');panel(axes[1],'B');save(f,FIG/'electrical_scaling')

# Training diagnostics belong to the supplement.
f,axes=plt.subplots(2,1,figsize=DOUBLE,layout='constrained')
for i,stage in enumerate(['stage1','stage2']):
    rows=history[stage];a=axes[i]
    a.plot([r['epoch'] for r in rows],[r['train_total'] for r in rows],label='Training',color='#0072B2')
    a.plot([r['epoch'] for r in rows],[r['validation_total'] for r in rows],label='Validation',color='#E69F00')
    epoch=e6['training'][stage+'_best_epoch'];a.axvline(epoch,color='#515A64',ls='--',label=f'Selected epoch {epoch}')
    a.set_ylabel('Composite loss');a.set_xlabel('Epoch');a.legend(ncol=3,loc='upper right');a.set_title(f'Stage {i+1}')
    panel(a,chr(65+i))
save(f,FIG/'training_history')

# Separate diffusion-pilot diagram; diagnostic and predictive paths are explicit.
f,ax=canvas()
ax.text(.01,.95,'A  M1 pilot training: measured optical target available',fontsize=16)
box(ax,(.02,.72),.22,.14,'DHM harmonic\ncoefficient maps',color='#F4EEF7')
box(ax,(.34,.72),.25,.14,'Autoencoder\noptical latent target',color='#F4EEF7')
box(ax,(.71,.72),.26,.14,'Conditional diffusion\nlatent denoiser')
arrow(ax,(.25,.79),(.33,.79));arrow(ax,(.60,.79),(.70,.79))
box(ax,(.34,.49),.25,.13,'Electrical sweeps,\ntrace and summaries')
arrow(ax,(.60,.555),(.84,.71))
ax.text(.04,.55,'Target-seeing\nreconstruction\ndiagnostic',fontsize=11,va='center')
ax.plot([.01,.99],[.40,.40],color='#AAB4BF',lw=1)
ax.text(.01,.34,'B  M1 pilot inference: electrical conditioning and sampled noise',fontsize=16)
box(ax,(.02,.12),.22,.13,'Electrical input\nand latent noise')
box(ax,(.34,.12),.25,.13,'Conditional denoising\n50 sampling steps')
box(ax,(.71,.12),.26,.13,'Optical decoder\npredicted coefficients')
arrow(ax,(.25,.185),(.33,.185));arrow(ax,(.60,.185),(.70,.185))
ax.text(.50,.025,'Pilot split: train 2,3,5,6,8,9 V; validation 1,7 V; test 4,10 V. M1 only.',ha='center',fontsize=11)
save(f,FIG/'diffusion_pilot')

def table(rows,keys,precision):
    return '\n'.join(' & '.join(str(r[k]) if p is None else f'{float(r[k]):.{p}f}' for k,p in zip(keys,precision))+r' \\' for r in rows)
baseline_rows=[]
for kind,label in zip(kinds,labels):
    v=metric(kind,'validation');t=metric(kind,'test')
    baseline_rows.append(label+' & '+f"{v['measured_dynamic_circular_rmse_rad']:.4f} & {t['measured_dynamic_circular_rmse_rad']:.4f} & {t['measured_dynamic_circular_r2']:.4f}"+r' \\')
mode_rows=[]
for mode in MODE_COLORS:
    n=e6['per_mode_metrics']['test'][mode];b=e6['baselines']['voltage_frequency']['per_mode_metrics']['test'][mode]
    mode_rows.append(mode+' & '+f"{n['measured_dynamic_circular_rmse_rad']:.4f} & {b['measured_dynamic_circular_rmse_rad']:.4f} & {n['measured_dynamic_circular_r2']:.4f} & {n['harmonic_representation_circular_rmse_rad']:.4f}"+r' \\')
pilot_rows=[]
for cond in ['M1_4V','M1_10V']:
    vals={r['model']:r for r in e5['per_condition_metrics'] if r['condition_id']==cond}
    pilot_rows.append(cond.replace('_',r'\_')+' & '+f"{vals['ridge']['measured_cycle_circular_rmse_rad']:.4f} & {vals['latent_diffusion']['measured_cycle_circular_rmse_rad']:.4f}"+r' \\')
pilot_aggregate=[]
for split in ['validation','test']:
    vals=e5['aggregate_metrics'][split]
    pilot_aggregate.append(split.title()+' & '+' & '.join(f"{vals[m]['measured_cycle_circular_rmse_rad']:.4f}" for m in ['autoencoder','ridge','latent_diffusion'])+r' \\')
pooled_rows=[]
for split in ['train','validation','test']:
    vals=e6['aggregate_metrics'][split]
    pooled_rows.append(split.title()+' & '+' & '.join(f'{vals[k]:.4f}' for k in ['coefficient_rmse_rad','coefficient_r2','measured_dynamic_circular_rmse_rad','measured_dynamic_circular_r2'])+r' \\')
replacements={
    'BASELINE_ROWS':'\n'.join(baseline_rows),'MODE_ROWS':'\n'.join(mode_rows),
    'E3_ROWS':table(e3,['Model','RMSE (mV)','MAE (mV)','R2'],[None,3,3,6]),
    'E4V_ROWS':table(e4v,['Model','RMSE (V)','MAE (V)','R2'],[None,4,4,6]),
    'E4F_ROWS':table(e4f,['Model','Mean_RMSE (mV)','Mean_R2','Std_RMSE (mV)','Std_R2'],[None,6,6,6,6]),
    'SENSITIVITY_ROWS':'\n'.join(m+' & '+f'{lo:.3f}--{hi:.3f} & {v:.2f}'+r' \\' for m,lo,hi,v in sensitivity),
    'PILOT_ROWS':'\n'.join(pilot_rows),'PILOT_AGGREGATE':'\n'.join(pilot_aggregate),
    'POOLED_ROWS':'\n'.join(pooled_rows),
}
source=(HERE/'paper3_template.tex').read_text(encoding='utf-8')
for key,val in replacements.items():source=source.replace('@@'+key+'@@',val)
assert not re.search(r'@@[A-Z_]+@@',source)
labels_found=re.findall(r'\\label\{([^}]+)\}',source)
assert len(labels_found)==len(set(labels_found))
assert set(re.findall(r'\\(?:ref|eqref)\{([^}]+)\}',source))<=set(labels_found)
(HERE/'main.tex').write_text(source,encoding='utf-8')
sources=[
 'Reorganisation of Papers - Guide.pdf',
 'Experiment_6/Output/all_modes_full_seed29/metrics.json',
 'Experiment_6/Output/all_modes_full_seed29/provenance.json',
 'Experiment_6/Output/all_modes_full_seed29/split.json',
 'Experiment_6/Output/all_modes_full_seed29/training_history.json',
 'Experiment_6/virtual_microscope/metrics.py','Experiment_6/virtual_microscope/losses.py',
 'Experiment_6/virtual_microscope/baselines.py','Experiment_6/virtual_microscope/data.py',
 'Experiment_6/virtual_microscope/models.py','Experiment_6/virtual_microscope/training.py',
 'Experiment_5/pmut_dhm/preprocessing.py','Experiment_5/pmut_dhm/harmonics.py',
 'Experiment_5/Output/idea_pipeline/phase_prototype_v3/metrics.json',
 'Experiment_5/Output/idea_pipeline/phase_prototype_v2/metrics.json',
 'Experiment_3/results/extrapolation_metrics.csv','Experiment_3/results/aggregated_statistics.csv',
 'Experiment_4/results/test4_voltage_estimation_metrics.csv','Experiment_4/results/test5_forecasting_metrics.csv',
 'Experiment_4/results/experiment_4_summary.txt','Experiment_4/run_experiment_4.py',
 'Reports/Experiment_6_Peer_Reply_2026-10-06/verification.json',
]
sources += [str(p.relative_to(ROOT)).replace('\\','/') for p in sorted((RUN/'predictions').glob('*_10V_prediction.npz'))]
optical=Path('C:/Users/jaygo/.codex/attachments/d7002f16-2b77-4e59-98cb-e127037f0700/Pasted text.txt')
previous=ROOT/'Reports/Integrated_Paper_2026-10-13/main.tex'
audit={'date':'2026-11-05','guide_scope':'Paper 3; Experiment 6 central, 3/4 support, 5 separate pilot; 1/2 allocated to Paper 2',
       'source_hashes':{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sources},
       'optical_submission_A':{'path':str(optical),'sha256':hashlib.sha256(optical.read_bytes()).hexdigest(),
                               'structured_phasor_values':'Transcribed manuscript values; underlying result arrays/code not supplied'},
       'previous_integrated_manuscript_sha256':hashlib.sha256(previous.read_bytes()).hexdigest(),
       'model_training_or_inference_run':False,'saved_prediction_metrics_recomputed':verified_predictions,
       'scoring_mask_provenance':sorted({a['mask_provenance'] for a in provenance['acquisitions']}),
       'stored_test_mask_pixels':10000,'full_field_test_values_per_condition':640000,
       'figure_generation':'New styling from saved summaries, histories and prediction arrays; no image crop/smoothing',
       'forecast_correction_status':'Not rerun; historical leakage-affected scores labelled; corrected scores pending',
       'external_method_references':[
          {'title':'Denoising Diffusion Probabilistic Models','url':'https://arxiv.org/abs/2006.11239'},
          {'title':'A Simple Framework for Contrastive Learning of Visual Representations','url':'https://proceedings.mlr.press/v119/chen20j.html'}]}
(HERE/'evidence_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
print(json.dumps({'source':str(HERE/'main.tex'),'figure_count':len(list(FIG.glob('*.pdf'))),'verified_test_conditions':len(verified_predictions)},indent=2))
