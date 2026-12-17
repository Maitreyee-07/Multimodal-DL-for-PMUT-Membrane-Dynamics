from pathlib import Path
import csv
import json
from xml.sax.saxutils import escape

from reportlab.pdfgen import canvas
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image, KeepTogether
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_CENTER
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.pagesizes import A4

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUN = ROOT / 'Experiment_6/Output/all_modes_full_seed29'
metrics = json.loads((RUN / 'metrics.json').read_text())
verification = json.loads((HERE / 'verification.json').read_text())
rows = list(csv.DictReader((HERE / 'condition_mapping_50.csv').open(encoding='utf-8-sig')))
OUT = HERE / 'Experiment_6_DHM_Benchmark_Technical_Handover.pdf'
for name, filename in [('Body','calibri.ttf'),('Bold','calibrib.ttf'),('Italic','calibrii.ttf')]:
    pdfmetrics.registerFont(TTFont(name, str(Path('C:/Windows/Fonts') / filename)))
pdfmetrics.registerFontFamily('Body', normal='Body', bold='Bold', italic='Italic', boldItalic='Bold')
W,H=A4
M=47
CW=W-2*M
styles={
 'title':ParagraphStyle('title',fontName='Bold',fontSize=25,leading=29,spaceAfter=13,textColor=colors.black),
 'h1':ParagraphStyle('h1',fontName='Bold',fontSize=18,leading=22,spaceAfter=13,textColor=colors.black),
 'h2':ParagraphStyle('h2',fontName='Bold',fontSize=12,leading=15,spaceBefore=10,spaceAfter=6,textColor=colors.black,keepWithNext=True),
 'body':ParagraphStyle('body',fontName='Body',fontSize=10.5,leading=14.2,spaceAfter=8),
 'small':ParagraphStyle('small',fontName='Body',fontSize=9,leading=12,spaceAfter=7),
 'caption':ParagraphStyle('caption',fontName='Italic',fontSize=9,leading=12,spaceAfter=9),
 'eq':ParagraphStyle('eq',fontName='Body',fontSize=11,leading=16,spaceBefore=3,spaceAfter=10,leftIndent=14),
 'cell':ParagraphStyle('cell',fontName='Body',fontSize=9,leading=11.8),
 'tiny':ParagraphStyle('tiny',fontName='Body',fontSize=8,leading=10.3),
 'th':ParagraphStyle('th',fontName='Bold',fontSize=9,leading=11.5,textColor=colors.white),
}
story=[]
def p(text,style='body'):
    story.append(Paragraph(text,styles[style]))
def h(text):p(text,'h2')
def page(title):
    if story:story.append(PageBreak())
    p(title,'h1')
def table(headers,data,widths,font='cell'):
    entries=[[Paragraph(escape(str(x)),styles['th']) for x in headers]]
    entries += [[Paragraph(str(x), styles[font]) for x in row] for row in data]
    t=Table(entries,colWidths=widths,repeatRows=1,hAlign='LEFT')
    t.setStyle(TableStyle([
      ('BACKGROUND',(0,0),(-1,0),colors.HexColor('#263C4B')),
      ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#F3F5F6')]),
      ('GRID',(0,0),(-1,-1),0.4,colors.HexColor('#D9D9D9')),
      ('VALIGN',(0,0),(-1,-1),'MIDDLE'),
      ('LEFTPADDING',(0,0),(-1,-1),7),('RIGHTPADDING',(0,0),(-1,-1),7),
      ('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6),
    ]))
    story.extend([t,Spacer(1,9)])
def path(text):return escape(text).replace('/', '/<wbr/>').replace('_','_<wbr/>')
def footer(c,doc):
    c.setFont('Body',8)
    c.setFillColor(colors.HexColor('#555555'))
    c.drawString(M,27,'Experiment 6  |  DHM benchmark technical handover  |  6 October 2026')
    c.drawRightString(W-M,27,str(doc.page))

p('Experiment 6 DHM benchmark technical handover','title')
p('Processing conventions and evidence for the master document','h2')
p('Prepared 6 October 2026  •  Master document due 10 October 2026','small')
p('This document answers the six technical questions needed to compare the DHM frequency-sweep pipeline with the saved Experiment 6 benchmark. It defines the harmonic targets, processing steps, acquisition pairing, registration, scoring region and evaluation procedure, and records which artifacts are available.')
p('<b>The numerical benchmark can be reproduced from the prepared arrays. Physical acquisition equivalence is not yet established.</b> M1 frequency, voltage convention, absolute timing, device/session provenance and cross-mode alignment still require acquisition evidence. The original historical M1 checkpoint is missing; the later five-mode checkpoint is available.')
table(['Topic','Confirmed finding','Qualification'],[
 ['Target','Three harmonics; six 100 × 100 maps; radians','Uniform cycle angles assumed'],
 ['Sampling','Full 800 × 800 field sampled at stride 8','No membrane crop or antialiasing'],
 ['Repeat handling','Three DHM and electrical repeats retained','Acceptance is not independent validation'],
 ['Registration','Translation estimation executed; all shifts zero','Lowest similarity 0.28765'],
 ['Scoring','Full field; 64 phase positions per acquisition','No physical or optical-validity ROI'],
 ['Saved run','Seed 29; 1–8 V train, 9 V validation, 10 V test','Previously inspected test results'],
],[76,205,CW-281])
h('Scope of the verification')
p('All 100 prepared phase/electrical artifact hashes and all 15 Experiment 6 source hashes recorded by the five-mode run matched on 6 October. Pooled test RMSE, R² and representation residual were reproduced exactly. Four raw acquisitions were rebuilt with exact agreement in cycle, DC and coefficient arrays. The remaining 46 were not rebuilt. No training was rerun. [S1–S5, S10]')
p('Sections 1 to 9 answer the peer’s questions. The final sections provide a proposed comparison procedure, all 50 condition mappings and a source inventory. The proposed ROI procedure is not an executed result.','small')

page('1 Target definition and numerical conventions')
h('Basis and channel order')
p('At every retained pixel, an intercept and three sine/cosine pairs are fitted jointly by least squares. The coefficient tensor has shape (6, 100, 100), with channels C1, S1, C2, S2, C3, S3. The model predicts these six dynamic maps; DC is retained in the target artifact but is not a model output. [S6, S7]')
p('φ(θ, x, y) = DC(x, y) + Σ<sub>k=1</sub><super>3</super> [C<sub>k</sub>(x, y) cos(kθ) + S<sub>k</sub>(x, y) sin(kθ)]','eq')
p('Both basis terms have positive signs. For a single harmonic, A<sub>k</sub> = √(C<sub>k</sub>² + S<sub>k</sub>²), and the equivalent phase is ψ<sub>k</sub> = atan2(S<sub>k</sub>, C<sub>k</sub>), giving A<sub>k</sub> cos(kθ − ψ<sub>k</sub>). A different sine sign or angle origin will change the coefficient maps even when the physical motion is the same.')
h('Cycle angle and sign reference')
p('θ<sub>j</sub> = 2πj / 64,  j = 0, …, 63','eq')
p('Angle zero is the first numerically ordered stored frame in each repeat. The 64 positions exclude the duplicated endpoint. Uniform stroboscopic timing is an assumption recorded as <i>uniform_assumption_missing_strobo_metadata</i>. The numerical origin has not been verified against electrical-drive phase. Positive optical phase has not been calibrated to a physical direction of displacement. Use the artifact’s phase_positions_rad values when reproducing the saved numerical metrics. [S1, S6]')
h('Units and calibration')
p('The phase payload is read as little-endian float32 and used directly as radians. No nm/rad factor is applied during phase target generation or scoring. The configuration contains 63.17 nm/rad, explicitly marked provisional and requiring per-acquisition confirmation; this value is not used by the phase-only builder. Lateral pixel scale is unset. These outputs should therefore be labelled phase in radians, not displacement in nm or stress. [S1, S6]')
h('Spatial sampling')
p('The complete 800 × 800 field is sampled as <b>frame[::8, ::8]</b>, taking rows and columns 0, 8, …, 792. The result is 100 × 100. This is direct decimation, with no average pooling, interpolation, antialias filter or membrane crop. No target mask is applied before sampling. Registration is estimated after harmonic fitting on the downsampled grid. [S6]')
table(['Stored array','Shape','Meaning'],[
 ['coefficients','6 × 100 × 100','Dynamic cosine/sine amplitudes in rad'],
 ['dc','100 × 100','Intercept fitted to the unwrapped cycle'],
 ['cycle','64 × 100 × 100','Corrected circular repeat-average phase'],
 ['phase_positions_rad','64','Assumed vibration-cycle angles'],
], [118,112,CW-230])

page('2 Target generation and repeat handling')
p('The executed processing order matters. Subtracting a different reference, unwrapping spatially, averaging wrapped phase arithmetically, or pooling pixels would produce different targets. [S6]')
h('Frame selection and border correction')
p('Each condition has 193 source phase frames: three contiguous blocks of 64 phase positions plus one additional endpoint. The first 192 frames enter repeat processing. The final frame is used for endpoint closure QC, not as an additional fitting position. For repeat r and phase position j, the zero-based source index is 64r + j.')
p('The reader first applies stride 8. The correction border then comprises the outer eight rows and columns of the 100 × 100 image. The anchor is the first stored frame of the acquisition. For a downsampled frame F and anchor A, the scalar common-mode offset is')
p('δ = arg mean<sub>(x,y) in border</sub> exp[i(F(x,y) − A(x,y))]<br/>F<sub>corrected</sub> = wrap(F − δ), where wrap(a) = arg exp(ia)','eq')
p('The offset is subtracted from the whole image. This border is assumed to be a static reference; it is not a validated physical membrane boundary and is not the scoring mask. Common-mode offsets are stored in the QC summaries.')
h('Repeat assessment and averaging')
p('The initial consensus is the circular mean across repeats at each phase position and pixel. Each repeat receives an RMS score based on its circular difference from that consensus, averaged over phase and space. The rejection threshold is')
p('median(score) + max[0.05, 3.5 × 1.4826 × MAD(score)]','eq')
p('Rejection is enabled for at least three stored repeats, with a safeguard retaining at least two. All three DHM repeats were accepted for all 50 conditions. The final cycle is the circular mean of accepted repeats; a spatial repeat-coherence map is also saved. Electrical QC likewise retained all three repeats in every condition. The electrical waveform loader averages accepted sweep repeats. [S1, S6, S7]')
h('Temporal unwrapping and harmonic fitting')
p('The 64-position circularly averaged phase cycle is unwrapped independently at each pixel using <b>numpy.unwrap(cycle, axis=0)</b>. No spatial unwrapping is performed. The design matrix has columns 1, cos θ, sin θ, cos 2θ, sin 2θ, cos 3θ, sin 3θ. A pseudoinverse fits DC and the six coefficients simultaneously, which are stored as float32.')
p('The saved cycle remains wrapped; the temporal unwrapping occurs in the fitting workspace. The preprocessing harmonic_residual_rmse is calculated against this unwrapped fit. It differs from the circular representation residual used in Experiment 6 evaluation. [S6, S7]')
h('What is not provided by the current QC')
p('Repeat acceptance does not supply a validated invalid-pixel mask, independent measurement uncertainty or confirmed signal threshold. The binary reader rejects non-finite sampled values, but finite optical reconstruction failures can remain. The peer’s repeat-spread, invalid-pixel and signal-strength diagnostics can therefore add information beyond the present checks.')

page('3 Code and artifact handover')
p('Target construction is implemented under Experiment 5, while Experiment 6 loads prepared arrays and trains/evaluates the models. The current five-mode benchmark is versioned as <b>phase-h3-stride8-registered-translation-v1</b>. Use the saved prepared arrays for exact comparison before changing any preprocessing. [S1, S6, S7]')
table(['Component','Location relative to the project root'],[
 ['Dataset builder',path('Experiment_5/pmut_dhm/multimode.py')],
 ['DHM reader and processing',path('Experiment_5/pmut_dhm/dhm_io.py')+'<br/>'+path('Experiment_5/pmut_dhm/preprocessing.py')],
 ['Harmonic fit and registration',path('Experiment_5/pmut_dhm/harmonics.py')+'<br/>'+path('Experiment_5/pmut_dhm/registration.py')],
 ['Configuration',path('Experiment_5/config/dataset.json')],
 ['Current prepared dataset',path('Experiment_6/Data/phase_only_registered_v1/')],
 ['Five-mode run and checkpoint',path('Experiment_6/Output/all_modes_full_seed29/')+'<br/>Checkpoint: virtual_microscope.pt'],
 ['Scoring and training',path('Experiment_6/virtual_microscope/metrics.py')+'<br/>training.py and baselines.py in the same package'],
], [134,CW-134])
h('Prepared data and checkpoint availability')
p('The current dataset contains 50 phase NPZ files and 50 electrical NPZ files, plus experiment6_manifest.json, quality_control.json and dataset_build_summary.json. Phase files additionally contain summary_json, repeat_coherence, registration_json, coordinate_system_json, mode, voltage and configured drive frequency. The saved run includes normalization, split, training history, metrics, provenance, held-out predictions and baseline outputs.')
p('<b>The original M1 checkpoint has not been recovered.</b> Its documented location is Experiment_6/Output/m1_two_stage_v1/virtual_microscope_m1.pt. The available five-mode checkpoint is not a substitute for that historical model. Historical M1 prepared target arrays exist in Experiment_5/Output/idea_pipeline/, but they were not audited as replacements for the versioned five-mode targets. [S5, S9]')
h('Rebuilding into a new directory')
p('From Experiment_5, use the existing .venv-new interpreter with the following arguments. The output directory must be new or empty. This command retains the configured frequencies and assumptions; it does not validate acquisition pairing.','small')
p('.venv-new/Scripts/python.exe -m pmut_dhm<br/>--config config/dataset.json prepare-multimode<br/>--output ../Experiment_6/Data/phase_h3_rebuild<br/>--harmonics 3 --stride 8<br/>--reference-condition M1_1V --max-registration-shift 12','eq')
p('The present handover identifies local files; it does not embed the target NPZ arrays or model checkpoint in this PDF. To reproduce the analysis elsewhere, transfer the prepared dataset, relevant source packages and saved run artifacts with their relative directory structure intact.','small')

page('4 Acquisition pairing and frequency provenance')
p('The benchmark contains five mode/frequency settings at ten voltage labels each. Each complete voltage acquisition is one sample. The 9,650 raw phase frames are repeated temporal measurements within 50 acquisitions, not 9,650 independent learning examples. [S1, S2]')
table(['Mode','Configured kHz','Current DHM mode folder','Frequency qualification'],[
 ['M1','482.51','M1_481_52kHZ','Folder label 481.52 kHz; older note 841.52 kHz'],
 ['M2','1006.52','M2_1006520_Hz','Instrument metadata confirmation still needed'],
 ['M3','1842.60','M3_1842600_Hz','Fixed electrical workbook filename says 1.8462 MHz'],
 ['M4','1881.70','M4_1881700_Hz','Instrument metadata confirmation still needed'],
 ['M5','2282.70','M5_2282700_Hz','Instrument metadata confirmation still needed'],
],[37,72,154,CW-263])
h('M1 cannot yet be resolved from primary acquisition evidence')
p('482.51 kHz is the number used by the configuration and prepared manifest. A configuration note states that a user previously confirmed this value from strobo.xml, but that XML is absent from the available files. The current source folder says 481.52 kHz, and historical notes mention 841.52 kHz. These statements document the discrepancy; none proves which physical acquisition frequency is correct. The frequency_alias_verified flag is a configuration assertion, not a replacement for the original instrument record. [S1, S6, S9]')
p('Resolution requires a traceable instrument export or acquisition log identifying the relevant device, session, voltage, drive frequency and DHM capture. Preserve all original labels while recording the correction and its evidence. M3 requires the same treatment for the 1.8426 versus 1.8462 MHz discrepancy.')
h('Identity and voltage convention')
p('Every manifest entry carries device_id = pmut_device_1 and session_id = dataset_1. These are configured identifiers; they have not been independently matched to a physical device serial number or measurement-session record. Voltage values are 1–10 with voltage_convention = unspecified. Do not reinterpret them as Vpp, peak or RMS without instrument evidence. [S1]')
h('Folder mapping and overlap with the frequency sweep')
p('Appendix A lists all 50 condition IDs and current phase folders. The original QC paths are preserved in the companion CSV. M2–M5 were recorded under shorter mode folder names that no longer exist at those paths; current candidates are located by mode and voltage. Four raw rebuilds verify numerical correspondence only for M1_1V, M1_9V, M2_10V and M3_10V. All 50 current phase directories contain 193 phase files. [S10]')
p('Overlap with the peer’s 50 frequency-sweep conditions remains unknown. Compare acquisition IDs, original source paths, physical device/session records, verified frequencies, voltage conventions and repeat/capture identifiers. A matching mode or a matching number of conditions cannot establish either overlap or independence.')

page('5 Registration method and reproduced examples')
p('The reference is the downsampled M1_1V DC phase map. The code forms a texture signature from the gradient magnitudes of cos(DC) and sin(DC), subtracts the signature mean and applies a two-dimensional Hann window. Normalized Fourier phase correlation searches integer shifts within ±12 downsampled pixels. The returned similarity is a normalized dot product of the reference and translated moving signatures. [S6]')
p('Translation is applied to DC, all coefficient maps, the cycle and coherence. Nonzero shifts would use reflection at uncovered borders. The routine does not estimate rotation, scale or subpixel motion and has no similarity-based rejection. The saved reference entry is an identity transform. All 49 moving acquisitions also selected (0, 0). The minimum stored similarity is <b>0.2876499221 at M1_9V</b>.')
story.append(Image(str(HERE/'registration_examples.png'), width=CW, height=CW*1350/1950))
p('Figure 1. Registration rerun on 6 October from current raw phase files. Columns show the M1_1V reference signature, the moving signature before registration, after registration and their difference. The zero-shift results leave arrays unchanged. Signature colours are algorithm values, not displacement or physical strain.','caption')
p('The reproduced similarities are 0.287650 for M1_9V, 0.575449 for M2_10V and 0.926413 for M3_10V. Rebuilt cycle, DC and coefficient arrays matched saved arrays exactly for those conditions and M1_1V. These examples demonstrate computational reproducibility. They do not establish that the physical membrane is aligned across acquisitions, or that a zero shift is experimentally correct. [S10]')

page('6 Masking and the proposed fixed ROI')
h('Region used in the saved benchmark')
p('The saved run uses the entire 100 × 100 field for target normalization, supervision and scoring. All 10,000 pixels are retained; no physical membrane mask, optical-validity mask or DHM-response-derived ROI is recorded. The border used for common-mode correction has a separate purpose and does not restrict scoring. [S1, S2, S3]')
h('Recommended agreement for the joint comparison')
p('Adopt one fixed geometric membrane ROI per device, defined from independent geometry or a suitable reference image before comparing model outcomes. Record the reference image, coordinate origin, orientation, sampling rule, boundary convention and any transform into each session. Keep the ROI out of model inputs. This is a proposed change; no fixed-ROI benchmark has yet been executed.')
p('Maintain optical validity separately. A fixed geometric ROI describes the device area, while an acquisition-specific validity mask describes whether the optical reconstruction at a pixel is usable. Specify the scoring intersection and invalid-pixel denominator explicitly. An invalid fraction within the membrane ROI answers a different question from an invalid fraction over the full image.')
h('Existing software support')
p('Experiment 6 supports physical and optical masks for supervision and evaluation; neither is an inference input. The physical mask must be fixed within the declared device/session or explicitly derived from identified training calibration acquisitions. Training-calibration IDs are checked against the current split. Mask intersections are used for training and evaluation, and gradient losses retain only edges whose two pixels are valid. [S7, S8]')
p('This support does not retroactively make the saved full-field result a membrane-only result. Changing the ROI changes the metric population and potentially the target normalization and learned model. Preserve the old artifacts and version the new targets, masks, splits and results.')
h('Joint diagnostics to distinguish target quality from prediction error')
table(['Diagnostic','Definition to freeze before comparison'],[
 ['Invalid pixels','Optical validity rule, denominator and phase/repeat aggregation'],
 ['Repeat spread','Circular or unwrapped statistic; before/after common-mode correction'],
 ['Signal strength','Phase amplitude or RMS definition and evaluated spatial region'],
 ['Representation residual','Measured dynamic cycle versus its own H = 3 reconstruction'],
 ['Model comparison','Same acquisition pairing, ROI, split and target convention'],
],[110,CW-110])
p('Begin with verified matched acquisitions, including M1 and M2 high-voltage examples. Compare the original processing with the peer’s pipeline before retraining. Retain both the full-field and fixed-ROI scores, and examine a simple baseline alongside the neural model. Association between poor QC and larger error can motivate a target-quality explanation; it does not by itself establish causation.')

page('7 Exact evaluation definitions')
p('Let wrap(a) = arg exp(ia). Let C be the measured, common-mode-corrected circular repeat-average cycle; D the fitted DC map; P the predicted dynamic harmonic cycle; and T the target’s own dynamic harmonic reconstruction. The measured dynamic reference is Y = wrap(C − D). All comparisons use the stored phase positions. [S7]')
h('Circular RMSE and the reported measured cycle R squared')
p('e<sub>i</sub> = wrap(P<sub>i</sub> − Y<sub>i</sub>)<br/>Circular RMSE = √[(1/N) Σ<sub>i</sub> e<sub>i</sub>²]<br/>R²<sub>cycle</sub> = 1 − Σ<sub>i</sub> e<sub>i</sub>² / Σ<sub>i</sub>(wrap(Y<sub>i</sub>) − mean(wrap(Y)))²','eq')
p('The denominator uses the <b>arithmetic mean of wrapped target values</b>, not a circular mean. This is the specific implemented circular-residual R², and is not interchangeable with every statistic called circular R². A near-zero denominator yields an undefined value, serialized as null. Negative scores are possible; R² is not percentage accuracy.')
p('For a pooled split score, all retained pixels, phase positions and acquisitions are flattened and concatenated before the metric is calculated. Do not average per-condition R² values to reproduce it. The unmasked test pool has 5 × 64 × 100 × 100 = <b>3,200,000</b> samples. [S7, S10]')
h('Other saved scores')
table(['Metric','Target and residual'],[
 ['Coefficient RMSE and R²','Predicted versus target coefficient maps; ordinary differences'],
 ['Harmonic cycle RMSE and R²','P versus T; ordinary differences'],
 ['Measured dynamic cycle metrics','P versus Y; circular residuals as defined above'],
 ['Selected map metrics','One phase frame selected by maximum measured spatial RMS'],
],[166,CW-166])
p('The selected-frame figures are retrospective illustrations: their displayed angle is chosen using the measured target. Their scores differ from the complete-cycle scores. For comparison at caller-selected angles, freeze the angle rule without consulting held-out target response.')
h('Meaning of the representation residual')
p('Representation residual = √mean[wrap(T − Y)²]','eq')
p('The reported <b>0.15868663385639747 rad</b> is this quantity pooled over the five 10 V test conditions. It compares measured DHM with its own fitted three-harmonic representation. It is not neural-model error, repeat uncertainty or a guaranteed lower bound for every predictor. The least-squares fit minimizes ordinary unwrapped residuals; circular scoring is a different objective. The stored preprocessing residual is also a different metric. [S2, S6, S7, S10]')

page('8 Saved results and target representation checks')
p('The following values belong to the saved five-mode full-input run with seed 29. They provide a numerical reference for matching the benchmark and should not be presented as a controlled improvement over the historical M1-only experiment. [S2]')
table(['Split','Acquisitions','Cycle RMSE rad','Cycle R²','Representation rad'],[
 [s.capitalize(),len(metrics['split'][s]),f"{metrics['aggregate_metrics'][s]['measured_dynamic_circular_rmse_rad']:.6f}",f"{metrics['aggregate_metrics'][s]['measured_dynamic_circular_r2']:.6f}",f"{metrics['aggregate_metrics'][s]['harmonic_representation_circular_rmse_rad']:.6f}"] for s in ['train','validation','test']
],[65,79,113,99,CW-356])
h('Per condition results at 10 V')
test_records=sorted([x for x in metrics['per_condition'] if x['split']=='test'],key=lambda x:x['condition_id'])
table(['Condition','Neural cycle RMSE rad','Neural cycle R²','Representation residual rad'],[
 [x['condition_id'],f"{x['measured_dynamic_circular_rmse_rad']:.6f}",f"{x['measured_dynamic_circular_r2']:.6f}",f"{x['harmonic_representation_circular_rmse_rad']:.6f}"] for x in test_records
],[83,139,118,CW-340])
p('M1 and M2 have the largest neural errors and the largest three-harmonic representation residuals among these test conditions. This supports prioritizing them for QC comparison. It does not establish that target quality explains the whole model error; representation truncation, phase-reference differences, registration, acquisition pairing and model limitations must be separated.')
h('Recomputed values')
p('The verification rerendered predicted and target harmonic cycles from saved coefficient arrays and evaluated them against the stored measured dynamic cycles. It reproduced pooled test circular RMSE <b>0.6639533875333061 rad</b>, cycle R² <b>0.7097588521331343</b> and representation residual <b>0.15868663385639747 rad</b>. [S10]')
p('All test conditions have the same retained sample count in this run. The pooled circular RMSE is therefore the square root of the mean per-condition squared RMSE, rather than the arithmetic mean of per-condition RMSE. Pooled R² additionally uses a common target mean across the entire pool.')
h('Why a baseline remains necessary')
p('On the same saved split, the per-mode voltage/frequency ridge baseline has test circular RMSE 0.6144 rad, compared with 0.6640 rad for the neural model. With only one configured DHM frequency per mode, this baseline comparison does not demonstrate unseen-frequency prediction. A target-quality investigation should retain matched simple baselines rather than attributing all differences to the neural architecture. [S4]')

page('9 Seeds model selection and test exposure')
table(['Setting','Saved five mode run'],[
 ['Random seed','29 for Python, NumPy and PyTorch'],
 ['Acquisition split','Train 1–8 V; validation 9 V; test 10 V in every mode'],
 ['Input set','Full X/Y sweep and measured metadata; electrical phase encoded as sine/cosine'],
 ['Maximum epochs','Stage 1: 250; Stage 2: 400'],
 ['Initial learning rates','Stage 1: 0.0008; Stage 2: 0.0005'],
 ['Weight decay','0.0001'],
 ['Early stopping','Patience 45; minimum stopping epoch 60'],
 ['Selected epochs','Stage 1: 42; Stage 2: 207'],
 ['Selected validation losses','Stage 1: 0.8438740969; Stage 2: 0.3741079569'],
],[167,CW-167])
p('Each stage stores its best model according to that stage’s composite validation loss, with an improvement threshold of 10⁻⁶. Learning-rate scheduling also uses validation loss. Minimum stopping epoch 60 does not prevent selecting an earlier best checkpoint. Target/input normalization is fitted from training data. Baseline ridge regularization is chosen on validation dynamic circular RMSE from 0.01, 0.1, 1, 10 and 100. [S2, S7]')
h('Completed runs versus supported protocols')
p('Seeds 17, 29 and 43, input ablations and leave-one-voltage-out evaluation are documented as supported protocols. No completed multi-seed or LOOV benchmark is available in the saved results audited here. They should not be reported as executed experiments. A future outer voltage fold holds one voltage out, uses the next level cyclically for validation and trains on the remaining levels. [S8]')
h('The historical M1 experiment is a different comparison')
p('The historical M1 split was train 2, 3, 5, 6, 8 and 9 V; validation 1 and 7 V; test 4 and 10 V. Documentation reports selected epochs 31 and 171 and test circular RMSE 0.7243 rad. The original run/checkpoint is absent, so its seed cannot be confirmed from an original saved run artifact. Its test composition and preprocessing differ from the later five-mode benchmark. [S9]')
h('What can be said about 10 V tuning')
p('The saved training code uses validation, not 10 V test loss, for epoch selection. However, the 10 V results have already been inspected and discussed. The artifacts do not establish that every human architecture, preprocessing or configuration decision was independent of those results. Treat these scores as exploratory. Freeze the comparison protocol before using an untouched acquisition or independent session/device for final confirmation. [S7, S9]')

page('10 Remaining evidence and comparison procedure')
p('The following items are needed to turn numerical agreement into a defensible comparison between the two pipelines. These are proposed actions, not claims of completed validation.')
table(['Item','Evidence or decision needed','Current status'],[
 ['Frequency','Original DHM instrument record and electrical pairing for M1 and M3','Unresolved'],
 ['Voltage','Generator/amplifier convention and measurement location','Unspecified'],
 ['Timing','Stroboscopic phase positions and drive-reference convention','Uniform positions assumed'],
 ['Identity','Physical device and acquisition-session identifiers','Configured labels only'],
 ['Overlap','Peer manifest joined to source capture/repeat records','Not established'],
 ['Registration','Independent geometry/reference checks and accepted alignment rule','Identity shifts reproduced'],
 ['ROI','Fixed geometric boundary and separate optical validity rule','Proposed'],
 ['Historical M1 model','Original checkpoint and matching config/split/normalization','Missing'],
],[80,291,CW-371])
h('Suggested sequence')
p('<b>1.</b> Exchange acquisition manifests and reconcile device, session, frequency and voltage conventions. Preserve original folder labels and add verified corrections with their evidence.')
p('<b>2.</b> Freeze the geometric ROI and optical-validity rule. Record whether the common-mode border is physically static and whether either pipeline needs a different reference rule.')
p('<b>3.</b> Compare the pipelines on the same raw acquisitions using identical angle origin, sampling, repeat selection and harmonic conventions. Start with the four reproduced examples and the remaining M1/M2 high-voltage cases.')
p('<b>4.</b> Compare coefficient maps, full-cycle residuals, invalid-pixel fractions, repeat spread and signal strength. Report changes due to preprocessing separately from changes due to model fitting.')
p('<b>5.</b> Run matched baselines and neural models on frozen targets and splits. Report full-field and ROI results under separate version labels. Reserve new, untouched acquisitions for final confirmation.')
h('Interpretation for the master document')
p('The present evidence supports reproducible electrical-to-dynamic-phase computation within the configured dataset. It does not yet establish calibrated displacement, verified acquisition overlap, independently validated registration or generalization to the peer’s frequency sweep. The representation residual and repeat diagnostics can identify where target review is most useful, but cannot alone explain the M1 and M2 prediction errors.')

for part, subset in enumerate([rows[:25], rows[25:]], start=1):
    page(f'Appendix A Acquisition mapping part {part}')
    p('All rows: device label pmut_device_1; session label dataset_1; voltage convention unspecified. Voltage is encoded in the condition ID. Frequencies below are configured values, not independently verified actual frequencies. Actual-frequency fields remain unresolved.','small')
    p('Phase folders are relative to <b>Dataset/DHM/Dataset 1/</b>. Every listed current directory contains 193 phase files. M2–M5 candidates were located by mode and voltage; only the explicitly rebuilt examples have been compared numerically with raw files.','small')
    mapping=[]
    for x in subset:
        folder=x['current_candidate_dhm_bin_directory'].replace('\\','/').split('Dataset/DHM/Dataset 1/',1)[1]
        split='Train' if float(x['voltage_v'])<=8 else 'Val' if float(x['voltage_v'])==9 else 'Test'
        mapping.append([x['condition_id'],f"{float(x['configured_drive_frequency_hz'])/1000:.2f}",path(folder),split,f"{float(x['registration_similarity']):.3f}"])
    table(['Condition','kHz','Current phase folder','Split','Similarity'],mapping,[64,56,253,43,CW-416],font='tiny')
    p('All shifts are (0,0). Repeats 1, 2 and 3 were retained for DHM and electrical data. The companion CSV also preserves original QC paths, current paths, workbook pairing, prepared artifacts and frequency provenance. A nested Bin/Bin path is intentional where present. [S1, S10]','small')

page('Appendix B Source and verification inventory')
p('Paths are relative to the PMUT - MEMS Project root. These sources identify the records supporting this handover; the PDF does not embed their binary payloads. All scientific findings above come from project code and saved acquisition/model artifacts.')
sources=[
 ('S1','Prepared dataset and acquisition QC','Experiment_6/Data/phase_only_registered_v1/','experiment6_manifest.json; quality_control.json; dataset_build_summary.json; phase and electrical NPZ files.'),
 ('S2','Saved five mode metrics and configuration','Experiment_6/Output/all_modes_full_seed29/metrics.json','Includes config, selected epochs, aggregate, per-mode and per-condition metrics.'),
 ('S3','Saved split normalization and provenance','Experiment_6/Output/all_modes_full_seed29/','split.json; normalization.json; provenance.json; training_history.json.'),
 ('S4','Saved baseline comparison','Experiment_6/Output/all_modes_full_seed29/baselines/metrics.json','Baseline scores under the same saved acquisition split.'),
 ('S5','Available five mode checkpoint and predictions','Experiment_6/Output/all_modes_full_seed29/','virtual_microscope.pt; predictions/. Original M1 checkpoint is absent.'),
 ('S6','Target construction and configuration','Experiment_5/pmut_dhm/','multimode.py; preprocessing.py; harmonics.py; dhm_io.py; registration.py; electrical.py. Config: Experiment_5/config/dataset.json.'),
 ('S7','Metric and training implementations','Experiment_6/virtual_microscope/','metrics.py; training.py; data.py; baselines.py; losses.py.'),
 ('S8','Supported benchmark and masking protocol','Experiment_6/BENCHMARK_GUIDE.md','Supported commands are distinguished from completed saved experiments.'),
 ('S9','Historical context and latest prior report','Experiment_6/README.md','Also Reports/Experiment_6_Update_2026-10-02/Experiment_6_Latest_Results_and_Stress_Mapping_Roadmap.md.'),
 ('S10','Verification performed for this handover','Reports/Experiment_6_Peer_Reply_2026-10-06/','verification.json; verify_and_export.py; condition_mapping_50.csv; registration_examples.png.'),
]
for sid,title,location,detail in sources:
    story.append(KeepTogether([Paragraph(f'<b>{sid}  {title}</b>',styles['small']),Paragraph(path(location)+'<br/>'+escape(detail),styles['small'])]))
h('Limits of the verification')
p('The 100 matching input hashes establish that prepared artifacts agree with the saved run’s provenance. The 15 source hashes cover the Experiment 6 model package, not the historical Experiment 5 target-builder source. Four successful raw rebuilds establish current computational agreement for those four acquisitions; they do not prove the provenance or physical validity of every acquisition. No missing calibration or acquisition metadata have been inferred from numerical agreement.','small')

doc=SimpleDocTemplate(str(OUT),pagesize=A4,rightMargin=M,leftMargin=M,topMargin=42,bottomMargin=48,title='Experiment 6 DHM benchmark technical handover',author='PMUT MEMS Project',subject='Reproducible target processing acquisition pairing registration and evaluation')
doc.build(story,onFirstPage=footer,onLaterPages=footer)
print(OUT)
