"""Write the draft's source-transfer, figure and clarification registers."""
from pathlib import Path
import csv

HERE=Path(__file__).resolve().parent
def write(name,headers,rows):
    with (HERE/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(headers);w.writerows(rows)

write('transfer_register.csv',['source','original_material','primary_home','draft_destination','status','evidence_or_next_step'],[
 ('A','Experimental optical reconstruction and unwrapping derivations','Paper 1','Brief context in sections 2-3','Refer; do not reproduce full derivation','Updated Paper 1 reference and shared apparatus asset'),
 ('A 4.3','Linear / per-pixel cubic / shared-cubic / mean / nearest-field voltage models','Paper 3','Section 4.2','Formulations transferred','Underlying implementation and train-only fitting/mask provenance needed'),
 ('A 4.4','Complex prediction metrics and repeat-based epsilon','Paper 3','Section 5.4','Definitions transferred with original target/units','Repeatability methodology remains primarily Paper 1'),
 ('A 5.5 and Table 6','Masked fundamental-phasor voltage extrapolation','Paper 3','Table 5 and section 5.4','Manuscript-reported; not independently regenerated','Obtain source arrays, selection rule, masks and code; M2 not supplied'),
 ('A 6.1','Interpretation of M1/M2 prediction difficulty','Paper 3','Sections 5.3 and 7','Transferred with causal qualification','Harmonise masks/targets before strong attribution'),
 ('A 5.1-5.4','Processing checks, masks, resonance, voltage response, target-quality characterisation','Paper 1','Only prediction-relevant context','Primary home elsewhere','Avoid full optical tables and repeated mask figures'),
 ('B','Scalar target and transition from scalar curve to field','Paper 2','Introduction context','Concise context only','Full B submission was not supplied with this drafting request'),
 ('B','Physical/GRU scalar models and full scalar results','Paper 2','Referenced by scope only','Excluded from Paper 3 results','Do not fill with Experiment 6 metrics'),
 ('C Experiment 1','Electrical frequency interpolation and detector selections','Paper 2','Excluded','Allocated elsewhere by guide','Correct peak/mode naming and row-split claims in Paper 2'),
 ('C Experiment 2','Pooled regressors, autoencoder and UMAP','Paper 2','Excluded','Allocated elsewhere by guide','Correct all-M1 labels and subsampling/row-split claims in Paper 2'),
 ('C Experiment 3','Electrical voltage extrapolation, scaling, ratio and drift','Paper 3','Section 6.1 and supplement S1','Saved results retained with qualifications','Per-mode/one-hot interaction comparators pending'),
 ('C Experiment 4','Classification','Paper 3','Section 6.1 and supplement S2.1','Saved accuracy retained; feature description corrected','Export exact condition predictions/confusion arrays'),
 ('C Experiment 4','Envelope FFT and spectral interpretation','Paper 3','Supplement S2.2','Historical implementation described; causal claims withheld','Correct magnitude labels; assess detrending/windowing'),
 ('C Experiment 4','Cross-mode voltage-trend correlation','Paper 3','Supplement S2.3','Retained as correlation; not coupling','Trend-adjusted or independent coupling evidence pending'),
 ('C Experiment 4','Inverse-voltage estimation','Paper 3','Supplement S2.4','Saved scores retained; known-mode input explicit','Exact scatter predictions needed for style-compliant replot'),
 ('C Experiment 4','Stability and half-recording prediction','Paper 3','Supplement S2.5','Historical leakage-affected scores documented','Corrected pre-boundary-only run pending'),
 ('C Experiment 5','M1 conditional latent diffusion and autoencoder diagnostic','Paper 3','Section 6.2 and supplement S3','Separate pilot; own split and aggregation','No direct ranking against Experiment 6'),
 ('C Experiment 6','Phase coefficients, architecture and baselines','Paper 3','Sections 2-5; supplement S4','Central study, saved run','Five saved test-condition cycle errors numerically reproduced'),
 ('C Experiment 6','Additional maps, training and retrieval','Paper 3','Supplement S4','Saved diagnostics; no causal ablation claim','Future ablations listed as pending'),
 ('C 7.4','Stress inference','Paper 3','Section 8','Outlook only','Calibration, correct-device mechanics and independent validation absent'),
])

write('figure_register.csv',['figure','message','purpose','source_information','editable_source','responsibility','status','remaining_requirement'],[
 ('1','Coefficients render dynamic phase; 40/5/5 condition split','Explain target and leakage boundary','Saved split.json and coefficient contract','build_draft.py; figures/representation_split.svg','Jay/Karm; individual owner to confirm','Drawn from executed representation and split','None for rough schematic'),
 ('2','Optics used in training/scoring; electrical inference','Explain architecture information flow','models.py, losses.py, training.py','build_draft.py; figures/architecture.svg','Jay/Karm; individual owner to confirm','Implementation schematic; not apparatus','Team code review before ready status'),
 ('3','Ridge beats neural on matched pooled and per-mode errors','Make baseline value explicit','Seed-29 metrics.json','build_draft.py; figures/matched_comparison.svg','Jay/Karm; individual owner to confirm','Replotted saved metrics','Independent runs and ablations pending'),
 ('4','Measured/predicted/error examples for M1 and M4','Show spatial behaviour and residuals','Saved 10 V prediction NPZs','build_draft.py; figures/inference_main.svg','Jay/Karm; individual owner to confirm','Replotted arrays; no crop/smoothing; fixed colour limits','Physical lateral calibration still absent'),
 ('S1','Electrical mean and amplitude-per-voltage scaling','Support scalar extrapolation interpretation','Experiment 3 aggregated_statistics.csv','build_draft.py; figures/electrical_scaling.svg','Jay/Karm; individual owner to confirm','Replotted saved summaries','Drive convention pending'),
 ('S2','Separate diffusion pilot; diagnostic vs predictor','Explain different conditioning and split','Experiment 5 configuration and pipeline','build_draft.py; figures/diffusion_pilot.svg','Jay/Karm; individual owner to confirm','Pilot schematic','Team review of complete pilot chain pending'),
 ('S3','Checkpoint selection and stage-specific loss behaviour','Show training history without claiming ablation','training_history.json and metrics.json','build_draft.py; figures/training_history.svg','Jay/Karm; individual owner to confirm','Replotted saved histories','No additional training required for rough figure'),
 ('S4','Additional test maps: M2 and M3','Retain spatial coverage of other modes','Saved prediction NPZs','build_draft.py; figures/inference_supp_23.svg','Jay/Karm; individual owner to confirm','Replotted arrays, fixed colour limits','Physical calibration pending'),
 ('S5','Additional M5 test map','Complete five-mode examples','Saved M5 prediction NPZ','build_draft.py; figures/inference_supp_5.svg','Jay/Karm; individual owner to confirm','Replotted array, fixed colour limits','Physical calibration pending'),
 ('Planned apparatus','Combined electrical/DHM measurement arrangement','Provide physical context','Device, instrument, drive, receiver and optical assets from coordinator','Not supplied','Coordinator and paper leads; owner to confirm','Pending shared asset','Use actual apparatus and verified calibration'),
 ('Planned diagnostics','Classification, inverse scatter and corrected FFT','Visualise the supporting analyses','Existing PNGs plus reusable per-condition/spectral arrays','Original Experiment_4 script; replot pending','Contributor to confirm','Historical images exist; corrected shared-style plots pending','Export arrays, correct axes/processing and document units'),
 ('Planned ablations','Value of measured electrical inputs and losses','Test causal model contribution','New controlled matched evaluations','Not yet executed','Contributor to confirm','Pending','No placeholder performance bars fabricated'),
])

write('clarification_register.csv',['guide_issue','topic','paper3_relevance','status_in_draft','evidence','next_action','owner'],[
 (1,'Future-sample leakage','Direct','Historical scores labelled; corrected result pending','Experiment_4/run_experiment_4.py','Use pre-boundary-only features and rerun forecast','To be assigned by leads'),
 (2,'UMAP mode labels','Paper 2','Not imported into Paper 3','Experiment 2 all-M1 label audit','Correct labels in Paper 2','Paper 2 team'),
 (3,'Detected peaks vs modes','Paper 2','Not imported into Paper 3','Experiment 1 detector windows','Resolve naming in Paper 2','Paper 2 team'),
 (4,'Random-row split','Paper 2','No row-split generalisation result imported','Experiments 1-2','Grouped evaluation if independent-acquisition claims made','Paper 2 team'),
 (5,'Baseline fairness','Direct for Experiment 3','Integer-mode caveat retained','Experiment 3 features; spatial baseline code','Per-mode/one-hot voltage-interaction electrical comparator','To be assigned by leads'),
 (6,'Classification and inverse inputs','Direct','Mean amplitude and supplied inverse mode explicit','Experiment 4 feature lists','Export condition predictions and confusion arrays','To be assigned by leads'),
 (7,'Envelope FFT','Direct','Magnitude/first-bin interpretation corrected in prose; no corrected plot claimed','Experiment 4 FFT code','Check sample rate; detrend/window; replot magnitude','To be assigned by leads'),
 (8,'Correlation vs coupling','Direct','Only correlation across drive conditions claimed','Experiment 4 summary/code','Trend-adjusted or independent coupling analysis','To be assigned by leads'),
 (9,'SNR/drift/causality','Direct','Mean/SD ratio and within-record fluctuations defined','Experiment 3 summaries and Experiment 4 code','Independent repeat/calibration evidence for stronger claims','To be assigned by leads'),
 (10,'Phase vs intensity','Direct','Phase coefficients only; intensity not executed','Saved output contract','Keep intensity as proposed extension','To be assigned by leads'),
 (12,'Meaning of physics-informed','Direct','Harmonic/phase-aware representation; no validated equilibrium loss','losses.py','Review terminology against implementation','To be assigned by leads'),
 (13,'Diagnostic vs prediction','Direct','Training/inference/target table; autoencoder diagnostic explicit','Saved configurations and code','Obtain same contract for transferred phasor outputs','To be assigned by leads'),
 (14,'Pilot vs principal model','Direct','Separate split and averaging retained','Experiment 5 and 6 JSON metrics','Matched rerun only if direct superiority claim desired','To be assigned by leads'),
 (15,'Neural benefit','Central','Ridge advantage stated accurately; constant within-mode frequency explicit','Saved matched metrics and provenance','Voltage/electrical/combined and direct-decoder/loss ablations','To be assigned by leads'),
 (16,'Test use during development','Central','Exploratory role disclosed','Original combined draft and inspected 10 V outputs','Document development history; untouched evaluation if available','To be assigned by leads'),
 (17,'Optical pipeline and masks','Central','Full-field vs masked-phasor distinction explicit','provenance.json; submission A','Version processing/masks and harmonise if comparing','To be assigned by leads'),
 (18,'Registration and frame selection','Central','Zero shifts and retrospective maximum-RMS display explicit','Audit and saved prediction archives','Supply registration diagnostics and resolve interpretation','To be assigned by leads'),
 (19,'Noise vs representation error','Central','0.1587 rad is representation residual; repeat-based epsilon kept distinct','Metric code and submission A','Obtain original repeat arrays for transferred epsilon','To be assigned by leads'),
 (20,'Nonlinear voltage response','Context','A interpretation cited without mechanistic proof','Submission A voltage/shape observations','Repeat/delivered-drive checks remain Paper 1 evidence','Paper 1 team with leads'),
 (21,'Resonance/Q definitions','Context','Configured drive values are not fitted resonances; no resonance table imported','Spatial provenance; companion study','Resolve shared observable/definition in Paper 1/2','Paper 1/2 teams'),
 (22,'Scalar target/normalisation','Paper 2','Only brief scalar-to-field context','B not supplied','Keep full scalar target analysis in Paper 2','Paper 2 team'),
 (23,'CV grouping of M3/M4','Paper 2','Not imported into spatial 40/5/5 protocol','Paper 2 study','Save independent fold manifest in Paper 2','Paper 2 team'),
 (24,'GRU seeds/features','Paper 2','No GRU configuration invented','B not supplied','Executed configuration belongs to Paper 2','Paper 2 team'),
 (25,'Inconsistent scalar numbers/plots','Paper 2','No scalar-model numbers imported','Guide issue 25','Resolve authoritative metric outputs in Paper 2','Paper 2 team'),
 (26,'Acquisition pairing','Central','M1/M3 discrepancies explicitly unresolved','Spatial manifest/provenance and audit','Original metadata and shared verified manifest','To be assigned by leads'),
 (27,'Units and calibration','Central','Voltage label, phase rad, unverified displacement and grid scale distinguished','Saved input/output contract and submission A','Verify delivered voltage, wavelength/geometry and lateral scale','To be assigned by leads'),
 (28,'Traceability/completion','Central','Source hashes, saved-array checks and three registers supplied','evidence_audit.json','Team code review and independent reproduction before final ready status','To be assigned by leads'),
])
print('Wrote transfer, figure and clarification registers.')
