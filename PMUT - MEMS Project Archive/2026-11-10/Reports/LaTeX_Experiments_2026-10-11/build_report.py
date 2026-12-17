"""Build the complementary report from saved experiment records; no model retraining."""
from pathlib import Path
import csv
import hashlib
import json
import shutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
FIGURE_SOURCES = {
    'electrical_extrapolation_errors.png': 'Experiment_3/results/9_error_bars_per_mode.png',
    'inverse_voltage_predictions.png': 'Experiment_4/results/4_voltage_estimation.png',
    'training_curves.png': 'Reports/Experiment_6_Illustrated_Explanation_2026-10-06/assets/training_curves.png',
    'baseline_comparison.png': 'Reports/Experiment_6_Illustrated_Explanation_2026-10-06/assets/baseline_comparison.png',
    **{f'inference_m{n}.png': f'Experiment_6/Output/all_modes_full_seed29/comparisons/M{n}_10V_phase_comparison.png' for n in range(1,6)},
}
(HERE / 'figures').mkdir(exist_ok=True)
for name, relative in FIGURE_SOURCES.items():
    shutil.copy2(ROOT / relative, HERE / 'figures' / name)

def read_csv(relative):
    with (ROOT / relative).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))

def read_json(relative):
    return json.loads((ROOT / relative).read_text(encoding='utf-8-sig'))

def table_rows(records, columns, decimals):
    rows = []
    for record in records:
        cells = []
        for col, digits in zip(columns, decimals):
            value = record[col]
            cells.append(str(value) if digits is None else f'{float(value):.{digits}f}')
        rows.append(' & '.join(cells) + r' \\')
    return '\n'.join(rows)

e2 = read_csv('Experiment_2/Dataset2_Results/model_benchmarks.csv')
e3 = read_csv('Experiment_3/results/extrapolation_metrics.csv')
stats = read_csv('Experiment_3/results/aggregated_statistics.csv')
e4v = read_csv('Experiment_4/results/test4_voltage_estimation_metrics.csv')
e4f = read_csv('Experiment_4/results/test5_forecasting_metrics.csv')
e5 = read_json('Experiment_5/Output/idea_pipeline/phase_prototype_v3/metrics.json')
e5v2 = read_json('Experiment_5/Output/idea_pipeline/phase_prototype_v2/metrics.json')
e6 = read_json('Experiment_6/Output/all_modes_full_seed29/metrics.json')
umap = read_csv('Experiment_2/Dataset2_Results/umap_embeddings.csv')

derived = {}
ratio_rows = []
curves = []
colors = ['blue!75!black', 'orange!85!black', 'teal!80!black', 'violet!80!black', 'red!65!black']
for mode, color in zip(['M1','M2','M3','M4','M5'], colors):
    records = sorted((r for r in stats if r['Mode'] == mode), key=lambda r: float(r['Voltage']))
    ratios = [float(r['Mean_Amplitude_mV']) / float(r['Voltage']) for r in records]
    spread = 100 * (max(ratios)-min(ratios))/ratios[0]
    derived[mode] = {'sensitivity_min': min(ratios), 'sensitivity_max': max(ratios), 'range_over_1V_percent': spread}
    ratio_rows.append(f'{mode} & {min(ratios):.3f}--{max(ratios):.3f} & {spread:.2f}' + r' \\')
    coords = ' '.join(f"({r['Voltage']},{float(r['Mean_Amplitude_mV']):.5f})" for r in records)
    curves.append(r'\addplot[' + color + r',thick,mark=*] coordinates {' + coords + '};\n' + r'\addlegendentry{' + mode + '}')

e5rows = []
for split in ['validation','test']:
    m=e5['aggregate_metrics'][split]
    e5rows.append(split.title()+' & '+' & '.join(f"{m[k]['measured_cycle_circular_rmse_rad']:.4f}" for k in ['autoencoder','ridge','latent_diffusion'])+r' \\')
e5conditions=[]
for condition in ['M1_4V','M1_10V']:
    vals={x['model']:x['measured_cycle_circular_rmse_rad'] for x in e5['per_condition_metrics'] if x['condition_id']==condition}
    e5conditions.append(condition.replace('_',r'\_')+' & '+f"{vals['ridge']:.4f} & {vals['latent_diffusion']:.4f}"+r' \\')

e6rows=[]
for split in ['train','validation','test']:
    m=e6['aggregate_metrics'][split]
    e6rows.append(split.title()+' & '+' & '.join(f'{m[k]:.4f}' for k in ['coefficient_rmse_rad','coefficient_r2','measured_dynamic_circular_rmse_rad','measured_dynamic_circular_r2'])+r' \\')
labels={'voltage_frequency':'Voltage/frequency ridge','electrical_template':'Electrical-magnitude template','voltage_template':'Voltage-scaled template','summaries':'Electrical-summary ridge'}
baseline_rows=[]
for key in ['voltage_frequency','electrical_template','voltage_template']:
    b=e6['baselines'][key]['aggregate_metrics']
    baseline_rows.append(labels[key]+' & '+f"{b['validation']['measured_dynamic_circular_rmse_rad']:.4f} & {b['test']['measured_dynamic_circular_rmse_rad']:.4f} & {b['test']['measured_dynamic_circular_r2']:.4f}"+r' \\')
m=e6['aggregate_metrics']
baseline_rows.append('Two-stage neural model & '+f"{m['validation']['measured_dynamic_circular_rmse_rad']:.4f} & {m['test']['measured_dynamic_circular_rmse_rad']:.4f} & {m['test']['measured_dynamic_circular_r2']:.4f}"+r' \\')
b=e6['baselines']['summaries']['aggregate_metrics']
baseline_rows.append(labels['summaries']+' & '+f"{b['validation']['measured_dynamic_circular_rmse_rad']:.4f} & {b['test']['measured_dynamic_circular_rmse_rad']:.4f} & {b['test']['measured_dynamic_circular_r2']:.4f}"+r' \\')
ratios=[]
for mode in ['M1','M2','M3','M4','M5']:
    neural=e6['per_mode_metrics']['test'][mode]['measured_dynamic_circular_rmse_rad']
    base=e6['baselines']['voltage_frequency']['per_mode_metrics']['test'][mode]['measured_dynamic_circular_rmse_rad']
    ratios.append(f'({mode},{neural/base:.6f})')
nr=e6['aggregate_metrics']['test']['measured_dynamic_circular_rmse_rad']
br=e6['baselines']['voltage_frequency']['aggregate_metrics']['test']['measured_dynamic_circular_rmse_rad']
derived['neural_vs_baseline']={'rmse_excess_percent':100*(nr/br-1),'sse_skill':1-(nr/br)**2}
source=HERE/'report_template.tex'
text=source.read_text(encoding='utf-8')
replacements={
    'E2_ROWS':table_rows(e2,['Model','RMSE','R2'],[None,4,6]),
    'E3_ROWS':table_rows(e3,['Model','RMSE (mV)','MAE (mV)','R2'],[None,3,3,6]),
    'RATIO_ROWS':'\n'.join(ratio_rows), 'ELECTRICAL_CURVES':'\n'.join(curves),
    'E4V_ROWS':table_rows(e4v,['Model','RMSE (V)','MAE (V)','R2'],[None,4,4,6]),
    'E4F_ROWS':table_rows(e4f,['Model','Mean_RMSE (mV)','Mean_R2','Std_RMSE (mV)','Std_R2'],[None,6,6,6,6]),
    'E5_ROWS':'\n'.join(e5rows), 'E5_CONDITIONS':'\n'.join(e5conditions),
    'E6_ROWS':'\n'.join(e6rows),'BASELINE_ROWS':'\n'.join(baseline_rows),
    'MODE_RATIOS':' '.join(ratios),
    'RMSE_EXCESS':f'{100*(nr/br-1):.2f}', 'SSE_SKILL':f'{1-(nr/br)**2:.4f}',
    'DIFFUSION_GAIN':f"{100*(1-e5['aggregate_metrics']['test']['latent_diffusion']['measured_cycle_circular_rmse_rad']/e5['aggregate_metrics']['test']['ridge']['measured_cycle_circular_rmse_rad']):.2f}",
    'DIFFUSION_VAL_EXCESS':f"{100*(e5['aggregate_metrics']['validation']['latent_diffusion']['measured_cycle_circular_rmse_rad']/e5['aggregate_metrics']['validation']['ridge']['measured_cycle_circular_rmse_rad']-1):.2f}",
}
for key,value in replacements.items():
    text=text.replace('@@'+key+'@@',value)
assert '@@' not in text
out=HERE/'PMUT_Complementary_Experiments.tex'
out.write_text(text,encoding='utf-8')
sources=[
 'Experiment_1/result/trial_1/training_metrics.txt',
 'Experiment_2/Dataset2_Results/model_benchmarks.csv',
 'Experiment_2/Dataset2_Results/umap_embeddings.csv',
 'Experiment_3/results/extrapolation_metrics.csv',
 'Experiment_3/results/aggregated_statistics.csv',
 'Experiment_4/results/test4_voltage_estimation_metrics.csv',
 'Experiment_4/results/test5_forecasting_metrics.csv',
 'Experiment_4/results/experiment_4_summary.txt',
 'Experiment_5/Output/idea_pipeline/phase_prototype_v2/metrics.json',
 'Experiment_5/Output/idea_pipeline/phase_prototype_v3/metrics.json',
 'Experiment_6/Output/all_modes_full_seed29/metrics.json',
 'Experiment_6/virtual_microscope/models.py',
 'Experiment_6/virtual_microscope/losses.py',
 'Experiment_6/virtual_microscope/baselines.py',
 'Experiment_4/run_experiment_4.py',
 'Experiment_2/run_experiment_2.py',
 'Reports/Experiment_6_Peer_Reply_2026-10-06/verification.json',
]
audit={'document_date':'2026-10-11','source_hashes':{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sources},'derived_statistics':derived,'umap_audit':{'rows':len(umap),'mode_labels':sorted({r['Mode'] for r in umap}),'voltage_labels':sorted({float(r['Voltage']) for r in umap})},'experiment5_v2_v3_aggregate_metrics_identical':e5['aggregate_metrics']==e5v2['aggregate_metrics'],'model_retrained_for_document':False}
audit['figure_sources']={name:{'source':relative,'sha256':hashlib.sha256((ROOT/relative).read_bytes()).hexdigest(),'copied_without_modification':True} for name,relative in FIGURE_SOURCES.items()}
(HERE/'evidence_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
print(out)
