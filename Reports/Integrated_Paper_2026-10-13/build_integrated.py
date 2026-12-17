"""Integrate verified Experiments 1--6 into the supplied paper; no retraining."""
from pathlib import Path
import re
import json
import shutil
import hashlib
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
OLD = ROOT / 'Reports/LaTeX_Experiments_2026-10-11'
ATTACHMENT = Path('C:/Users/jaygo/.codex/attachments/65829f2c-582a-4354-854b-f4dc23d0614c/Pasted text.txt')
HERE.mkdir(exist_ok=True)
original = ATTACHMENT.read_text(encoding='utf-8-sig')
shutil.copy2(ATTACHMENT, HERE / 'teammate_original.tex')
prior = (OLD / 'PMUT_Complementary_Experiments.tex').read_text(encoding='utf-8')
paper = original

def change(old, new):
    global paper
    assert paper.count(old) == 1, (old[:100], paper.count(old))
    paper = paper.replace(old, new)

def grab(start, end):
    return prior.split(start, 1)[1].split(end, 1)[0].strip()

def block(start, end):
    return start + grab(start, end)

def clean(text):
    text = text.replace('the companion report', 'the optical analysis in this paper')
    text = text.replace("the companion's", "the optical analysis's")
    return text

change(r'\usepackage{graphicx}', r'''\PassOptionsToPackage{dvipsnames}{xcolor}
\usepackage{graphicx}
\usepackage{pgfplots}
\pgfplotsset{compat=1.17}
\usepackage[section]{placeins}
\usepackage{float}
\DeclareRobustCommand{\code}[1]{\path{#1}}
\setlength{\headheight}{16pt}
\renewcommand{\today}{13 October 2026}''')
change(r'\emergencystretch=1.5em', r'\emergencystretch=2em')
change('marginparwidth=1.9cm','marginparwidth=1.4cm')
change(r'\newcommand{\todo}[1]{\marginpar{\raggedright\scriptsize\color{red}#1}}',
       r'\newcommand{\todo}[1]{\par\noindent{\small\color{red}\textbf{Draft note:} #1}\par}')
change('%  Notes:   \\todo{...} prints a red margin note. Set \\drafttrue to',
       '%  Notes:   \\todo{...} prints a red inline draft note. Set \\drafttrue to')
change(r'\todo{Justify M2 unwrapping and harmonic choice (8 samples/cycle).}',
       r'\todo{Verify M2 unwrapping and harmonics: eight samples per cycle.}')
change('%     or:   pdflatex main && bibtex main && pdflatex main && pdflatex main',
       '%     or:   pdflatex main.tex (run twice; evidence bibliography is inline)')
change(r'\affil[1]{\placeholder{Department, Institution, City, Country}}', r'''\affil[1]{\placeholder{Department, Institution, City, Country}}
\affil[2]{\placeholder{Affiliation of M. Zaid: team confirmation required}}''')
# The supplied fallback did not check the main figures/ directory explicitly.
change(r'\IfFileExists{#1}{\includegraphics[width=#2]{#1}}{%', r'\IfFileExists{figures/#1}{\includegraphics[width=#2]{#1}}{%')
change(r'\dimexpr#2-2\fboxsep\relax',r'\dimexpr#2-2\fboxsep-2\fboxrule\relax')
change(r'\placeholder{Context.}', r'''Electrical measurements offer a compact description of a piezoelectric micromachined
ultrasonic transducer (PMUT), whereas stroboscopic digital holographic microscopy (DHM)
provides spatial reference measurements of membrane motion. This study combines the
team's optical characterisation with six computational experiments assessing what
electrical inputs can predict within the recorded acquisition conditions. The experiments
progress from scalar electrical interpolation and feature representations to voltage
extrapolation, operating-condition diagnostics, an M1 latent-diffusion prototype and a
five-mode two-stage electrical-to-spatial predictor. Electrical response extrapolation
from 1--8~V to 9--10~V gives a multilayer perceptron RMSE of 5.003~mV, while
leave-one-condition-out inverse-voltage estimation gives 0.3254~V. Spatial outputs are
three-harmonic phase-coefficient maps evaluated against measured dynamic phase cycles.
On the five-mode 10~V test partition, the neural predictor has pooled circular phase
RMSE 0.6640~rad, compared with 0.6144~rad for a per-mode voltage/frequency ridge
baseline. The earlier diffusion prototype improves its mean test error only at the
interpolation condition and is worse at 10~V. Saved inference images and training
histories document the behaviour of the executed models. Audits expose incorrect
embedding labels, future-data leakage in a temporal diagnostic and unresolved acquisition
pairing. The results support feasibility of supervised electrical-to-phase prediction
within known modes, but do not establish neural superiority, transfer to independent
devices or sessions, or calibrated stress inference. Optical fits and missing platform
details remain explicitly provisional in this integrated draft.''')
change(r'''PMUTs are flexural membranes whose acoustic output and mechanical reliability depend on
their dynamic mode shapes~\citep{placeholder_pmut_review}. \placeholder{Motivation.}
DHM recovers the out-of-plane displacement field from the reconstructed optical
phase~\citep{placeholder_dhm}, and stroboscopic illumination freezes the motion at chosen
points of the drive cycle~\citep{placeholder_stroboscopic}. \placeholder{Gap and
objective.}''', r'''The project asks how much of a PMUT's spatial motion can be predicted from its
electrical measurements. Electrical sweeps and receiver-envelope recordings are compact
observations, while DHM supplies the spatial reference needed to fit and assess that
prediction. The immediate target is optical dynamic phase on a calibrated acquisition
grid; mechanical stress is a later objective that requires additional physical validation.
\todo{Add verified PMUT, DHM and stroboscopic literature with Zaid.}

We distinguish scalar electrical prediction from spatial optical prediction. A good
frequency-to-receiver-amplitude fit does not establish recovery of a membrane field.
Likewise, spatial inference must be compared with simple drive-condition calibration
before assigning value to a learned electrical representation. The six experiment
numbers refer to computational project folders, rather than six independent physical
acquisition campaigns. The present paper integrates their saved evidence into the
measurement, modelling and evaluation sequence.''')
change('physical resonance models and matched baselines for scalar and spatial targets\n        under a common evaluation protocol', 'physical resonance models and matched baselines for scalar and spatial targets\n        under explicitly distinguished evaluation protocols')
change(r'''\placeholder{Acquisition-level correspondence (device/session, actual drive frequency,
voltage convention), not nominal labels only.} The spatial benchmark trains on 1--8~V,
validates on 9~V and tests on 10~V in each mode. \todo{Reserve an untouched session for
final confirmation if feasible.}''', r'''Acquisition identity is preserved at condition level. The configured M1 pairing uses
482.51~kHz, while current raw folder names contain 481.52~kHz and older notes contain
841.52~kHz; the original instrument XML is unavailable. M3 uses 1.8426~MHz for the
optical configuration but 1.8462~MHz in the electrical filename. Neither discrepancy
is resolved by declaring a label a typo. Device/session labels are configured identifiers,
and the voltage convention is not verified. Registration gives zero translation for every
stored condition, with minimum similarity about 0.288; this does not prove improved
alignment~\citep{audit}.

The five-mode Experiment~6 benchmark trains on 1--8~V, validates on 9~V and tests on
10~V in each mode, giving 40/5/5 acquisition conditions. Experiment~5 has a different
M1-only partition. \Cref{tab:experiment-alignment} records all six protocols. Samples
within a condition and repeated rows at the same frequency are correlated observations,
not independent acquisition replications. \todo{Reserve an untouched session for final confirmation.}

\begin{table}[htbp]\centering\small
\caption{Alignment of the six executed computational experiments. Electrical scalar
errors (mV or V) and spatial optical-phase errors (rad) are different observables.}
\label{tab:experiment-alignment}
\begin{tabularx}{\linewidth}{lYY}
\toprule Experiment & Inputs and target & Saved evaluation protocol\\
\midrule
1 & Frequency $\to$ receiver amplitude & 80/20 random rows in five detector windows\\
2 & Frequency $\to$ receiver amplitude; feature embeddings & 80/20 random rows; embeddings exploratory\\
3 & Mode and voltage $\to$ mean receiver amplitude & Train 1--8 V; test 9--10 V (40/10 conditions)\\
4 & Recording statistics $\to$ labels, voltage and later statistics & Leave one condition out; temporal branch has leakage\\
5 & Electrical records $\to$ M1 spatial coefficients & Train 2,3,5,6,8,9 V; validate 1,7 V; test 4,10 V\\
6 & Electrical sweeps/scalars $\to$ five-mode spatial coefficients & Train 1--8 V; validate 9 V; test 10 V (40/5/5)\\
\bottomrule
\end{tabularx}
\end{table}''')
change(r'''construction.} For blind evaluation, response-derived masks are built within the
training partition only. \Cref{fig:maskqc} shows the mask QC for each set.''', r'''construction and training-only provenance require confirmation.} A response-derived
mask should be fitted using training data alone for blind evaluation; that requirement
is not claimed to be verified for the existing optical draft. The Experiment~6 scores
below use stored per-acquisition validity masks on the 100$\times$100 target grid.
They are distinct from the response-threshold masks in \cref{tab:mask}.
\Cref{fig:maskqc} reserves space for the team's optical mask-QC figures.''')
change(r'''\hat{\bm{y}} = g(\bm{x}, m, V)$ for a known mode $m$ and drive voltage $V$.''', r'''\hat{\bm{y}} = g(\bm{x}, m, V)$ for a known mode $m$ and drive voltage $V$.
In the saved tensor implementation the six channels store cosine/sine coefficients
$(a_k,b_k)$ for $k=1,2,3$, equivalently real/negative-imaginary parts of
$\Ahat_k=a_k-\mathrm{i}b_k$. The neural network receives mode-related information
through its electrical sweep and configured-frequency metadata; no separate categorical
mode branch is implied by this notation. Per-mode baselines are fitted separately.
These coefficient maps describe phase, not an intensity image or stress field.''')

methods = r'''\subsection{Electrical modelling: Experiments 1--4}
\label{sec:electrical-methods}
\paragraph{Experiment 1: sweep interpolation.}
''' + grab(r'\paragraph{Purpose and implementation.}', r'\begin{table}[htbp]\centering') + r'''

\paragraph{Experiment 2: pooled regression and representations.}
''' + grab(r'\subsection{Frequency-only regression}', r'\begin{table}[htbp]\centering\small') + '\n\n' + grab(r'\subsection{Dense and binned embeddings}', r'\paragraph{Label audit.}') + r'''

\paragraph{Experiment 3: condition-level extrapolation.}
''' + grab(r'\subsection{Acquisition summaries and held-out predictions}', r'\begin{table}[htbp]\centering\small') + r'''

\paragraph{Experiment 4: five recording-statistic diagnostics.}
The same fixed-frequency records support mode/voltage classification, receiver-envelope
FFT analysis, voltage-by-mode correlation, inverse voltage regression, and second-half
statistic prediction. The supervised branches leave one condition out; MLP standardization
is fitted inside each training fold. Mode classification receives nine statistics including
absolute mean amplitude. Inverse regression receives mean amplitude, standard deviation
and the supplied mode code. The temporal branch includes a full-recording drift slope,
so its historical scores are explicitly separated from valid prospective prediction~\citep{e4}.
'''
change(r'\subsection{Baselines}', clean(methods) + '\n\n' + r'\subsection{Spatial baselines}')
baseline_methods = grab('Four spatial baselines were fitted independently', r'\begin{table}[htbp]\centering\small')
baseline_methods = 'Four spatial baselines were fitted independently' + baseline_methods
baseline_methods = baseline_methods.replace("the companion report's masked fundamental-phasor baselines", 'the response-masked fundamental-phasor analysis')
change(r'''\placeholder{Per-mode voltage/frequency ridge; electrical-magnitude template;
voltage-scaled template; electrical-summary ridge. State inputs of each.}''', baseline_methods)
e5_methods = grab(r'\subsection{Electrical conditioning and training design}', r'\subsection{Saved predictor comparison}')
e6_methods = grab('The executed neural input consists', r'\begin{figure}[htbp]\centering')
change(r'''\placeholder{Two-stage neural model (architecture, \num{301230} parameters, loss, seed);
physics + GRU residual model along the frequency coordinate.}''', r'''\subsubsection{Experiment 5: M1 conditional latent diffusion}
''' + e5_methods + r'''

\subsubsection{Experiment 6: deterministic two-stage cross-modal model}
\label{sec:two-stage-method}
The full run uses seed 29 and the 40/5/5 partition in
\cref{tab:experiment-alignment}. Stage limits are 250/400 epochs, with patience 45 and
minimum training duration 60 epochs. Checkpoints are selected by validation loss.
The executed neural input consists''' + e6_methods + r'''

\paragraph{Separate physical/GRU contribution.}
\placeholder{The physics-plus-GRU frequency-coordinate model needs its contributor's
executed configuration, evaluation split and saved results. It is not equated with
Experiments 1--6 or assigned their metrics.}''')
change(r'''where $\mathcal{M}$ is the evaluation mask. \placeholder{Define $\Rcyc$ precisely
(circular residuals, wrapped-target variance); amplitude statistics $\pctl$ and mean.}''', r'''Here $p$ indexes retained pixel--phase samples across a measured cycle, not only
one displayed map; $\mathcal{M}$ is the stored validity selection expanded over those
phase positions. The target is the measured cycle after subtraction of its fitted DC
component and wrapping to $[-\pi,\pi]$. Predictions are rendered from the three
harmonics at the recorded phase positions. The implemented cycle score is
\begin{equation}
\Rcyc=1-\frac{\sum_{p\in\mathcal M}\wrapop(\hat\phi_p-\phi_p)^2}
{\sum_{p\in\mathcal M}(\phi_p^{\rm wrap}-\overline{\phi^{\rm wrap}})^2}.
\label{eq:cycle-r2}
\end{equation}
The denominator uses ordinary variance of wrapped target phase, not circular variance;
a negligible denominator gives an undefined score. Coefficient RMSE/$R^2$ use ordinary
residuals on the six map channels. Experiment~6 concatenates all retained values before
computing pooled scores; Experiment~5 instead averages condition RMSEs arithmetically.
Their test errors therefore do not form a matched before/after comparison~\citep{e5,e6code}.
For optical amplitude summaries, $\pctl$ denotes the 99.5th percentile in the stated
region, and the mean is its area average. Their displacement calibration remains provisional.''')

# Put scalar results before spatial prediction, leaving the original optical blocks in place.
e1_results = block(r'\begin{table}[htbp]\centering', r'\section{Experiment 2:')
# The first occurrence is the overview, so select inside Experiment 1 explicitly.
e1_section = prior.split(r'\section{Experiment 1:',1)[1].split(r'\section{Experiment 2:',1)[0]
e1_results = r'\begin{table}' + e1_section.split(r'\begin{table}',1)[1]
e2_results = prior.split(r'\section{Experiment 2:',1)[1].split(r'\section{Experiment 3:',1)[0]
e2_results = r'\begin{table}' + e2_results.split(r'\begin{table}',1)[1]
e2_results = e2_results.split(r'\subsection{Dense and binned embeddings}',1)[0] + '\n\n' + r'\paragraph{Embedding label audit.}' + grab(r'\paragraph{Label audit.}', r'\section{Experiment 3:')
e3_results = prior.split(r'\section{Experiment 3:',1)[1].split(r'\section{Experiment 4:',1)[0]
e3_results = r'\begin{table}' + e3_results.split(r'\begin{table}',1)[1]
e3_results = e3_results.replace(r'\subsection{Response scaling, fluctuations and drift}', r'\subsubsection{Response scaling, fluctuations and drift}')
e4_results = grab(r'\subsection{Mode and voltage classification}', r'\section{Experiment 5:')
e4_results = r'\subsubsection{Mode and voltage classification}' + e4_results.replace(r'\subsection{',r'\subsubsection{')
scalar_results = r'''\subsection{Electrical modelling results: Experiments 1--4}
\label{sec:electrical-results}
\subsubsection{Experiment 1: electrical interpolation}
''' + e1_results + r'''
\subsubsection{Experiment 2: pooled regression and label audit}
''' + e2_results + r'''
\subsubsection{Experiment 3: high-voltage electrical extrapolation}
''' + e3_results + r'''
\subsubsection{Experiment 4: operating-state and temporal diagnostics}
''' + e4_results
change(r'\subsection{Electrical-to-spatial prediction}', clean(scalar_results) + r'''
\subsection{Experiment 5: M1 diffusion feasibility}
''' + grab(r'\subsection{Saved predictor comparison}', r'\section{Experiment 6:') + r'''

\subsection{Experiment 6: five-mode electrical-to-spatial prediction}
\label{sec:spatial-results}''')
change(r'''\caption{Spatial benchmark: validation (9~V) and test (10~V). \placeholder{Confirm
    inputs of every comparator.}}''', r'''\caption{Experiment 6 spatial benchmark from the saved five-mode seed-29 run:
    validation at 9~V and test at 10~V. All methods predict coefficient maps and are
    evaluated on the same stored validity masks; inputs are specified in Methods.}''')

metrics = json.loads((ROOT / 'Experiment_6/Output/all_modes_full_seed29/metrics.json').read_text())
per_mode=[]
for mode in ['M1','M2','M3','M4','M5']:
    n=metrics['per_mode_metrics']['test'][mode]
    b=metrics['baselines']['voltage_frequency']['per_mode_metrics']['test'][mode]
    per_mode.append(mode+' & '+f"{n['measured_dynamic_circular_rmse_rad']:.4f} & {b['measured_dynamic_circular_rmse_rad']:.4f} & {n['measured_dynamic_circular_r2']:.4f}"+r' \\')
train_figure = block(r'\begin{figure}[htbp]\centering'+'\n'+r'\includegraphics[width=\linewidth]{training_curves.png}', r'\subsection{Cross-modal retrieval}')
retrieval = grab(r'\subsection{Cross-modal retrieval}', r'\subsection{Pooled metrics and matched baseline comparison}')
pooled = grab(r'\subsection{Pooled metrics and matched baseline comparison}', 'Four spatial baselines were fitted independently')
comparison = 'The two-stage model has' + grab('The two-stage model has', r'\clearpage'+'\n'+r'\subsection{Saved spatial inference figures}')
comparison = comparison.replace(r'Table~\ref{tab:baseline}',r'Table~\ref{tab:benchmark}')
inference = grab(r'\subsection{Saved spatial inference figures}', r'\section{Evidence status and interpretation}')
spatial_results = r'''\paragraph{Pooled score interpretation.}
''' + pooled + comparison + r'''
\begin{table}[htbp]\centering\small
\caption{Experiment 6 test whole-cycle metrics by mode at 10~V. The comparator is
the per-mode voltage/frequency ridge. These are not the selected-frame scores printed
on the inference images.}
\label{tab:per-mode-test}
\begin{tabular}{lrrr}\toprule
Mode & Neural $\RMSEc$ (rad) & Ridge $\RMSEc$ (rad) & Neural $\Rcyc$\\\midrule
''' + '\n'.join(per_mode) + r'''
\bottomrule\end{tabular}\end{table}

\paragraph{Training and retrieval diagnostics.}
''' + train_figure + retrieval + r'''
\clearpage
\subsubsection{Measured and predicted phase maps}
''' + inference
change(r'''\placeholder{Per-mode breakdown (M1--M5), example predicted vs.\ measured maps, error
maps.}''', clean(spatial_results))

change(r'''\placeholder{Loop-closure validity, noise floor, representation error of the
three-harmonic fit.}''', r'''The saved Experiment~6 test partition has pooled harmonic-representation circular
RMSE 0.1587~rad, obtained by rendering the measured target coefficients and comparing
them with the measured dynamic cycle~\citep{e6metrics}. This is a target-representation
diagnostic, not a predictive model score or an independently measured noise floor.
\placeholder{The optical contributor must supply final loop-closure, noise-floor and
repeat-level validation with traceable figures and arrays.}''')
change(r'\placeholder{Value added by measured electrical information beyond drive settings.}', r'''The electrical experiments support interpolation and scalar condition estimation
within their recorded ranges. For spatial prediction, the simple voltage/frequency ridge
outperforms the full two-stage representation on the matched test domain. The electrical
magnitude template improves test RMSE over voltage scaling by only about 0.0007~rad.
These comparisons do not establish added predictive value from the complete electrical
encoder. The pooled neural squared-error skill relative to ridge is $-0.1679$; this
is a descriptive comparison of the saved run, not an uncertainty estimate.
Per-mode ridge gains occur in all five test modes. Training retrieval improves more
than held-out retrieval, and two correct test matches out of five are insufficient to
attribute a causal benefit to cross-modal alignment without ablations.''')
change(r'\placeholder{M1/M2 errors: target quality, spatial structure, amplitude, processing.}', r'''M1 and M2 have the largest neural whole-cycle errors in \cref{tab:per-mode-test}.
The spatial examples show broad response structure and remaining localized differences.
An image's visually smooth prediction does not prove an accurate physical field. Optical
quality, target representation and response amplitude can affect these scores; their
causal contributions are not separated by the saved run. The response-masked optical
statistics and the stored-grid spatial benchmark describe different regions and targets,
so their baselines and errors should not be merged into a single ranking.''')
change('One device and session; prediction of an unseen mode is not demonstrated.', 'Device/session identity is not independently verified; no transfer to an unseen mode, device or session is demonstrated.')
change(r'\item \placeholder{Further limitations.}', r'''\item Condition-level sample sizes are small. Experiments 1--2 use random rows;
        Experiment 4 forecasting leaks later information through drift; UMAP mode labels
        do not support five-mode separation.
  \item M1/M3 frequency-pairing discrepancies and the voltage convention remain unresolved.
  \item Multi-seed repeats, direct-decoder and loss-removal ablations, and leave-one-voltage-out
        spatial evaluation are not reported as completed runs.
  \item Experiment 5's version-2/version-3 aggregate metrics are identical, not independent
        replication. The historical M1-only Experiment 6 checkpoint is missing and excluded.
  \item Optical acquisition counts, mask results and resonance fits retained from the
        supplied draft require final contributor verification; missing optical figures
        remain labelled placeholders.''')
change(r'''\placeholder{Calibrated displacement, correct-device FEM, stress definitions,
uncertainty, independent validation.}''', r'''The executed models predict phase-coefficient maps. Converting these into dynamic
stress requires verified displacement calibration, physical lateral coordinates,
correct-device geometry and material properties, boundary conditions and an independently
validated mechanical model. Numerical differentiation of noisy spatial phase and
unverified geometry would introduce additional uncertainty. Neither an intensity head,
a stress output nor a validated equilibrium constraint was trained in the saved models.
The present results therefore do not validate stress inference.''')
change(r'\placeholder{Conclusion.}', r'''The six experiments establish a traceable progression from scalar electrical modelling
to supervised spatial-phase prediction, with explicit distinctions between their splits
and targets. The electrical MLP achieves 5.003~mV response extrapolation RMSE and
0.3254~V inverse-voltage RMSE within the observed condition grid. Spatial diffusion
provides inconsistent gains on two M1 test conditions. In the matched five-mode benchmark,
the two-stage neural model reaches 0.6640~rad pooled test circular RMSE, while a simple
per-mode voltage/frequency ridge reaches 0.6144~rad. The saved results support pipeline
feasibility but favour condition calibration over the tested neural representation.
Independent acquisition verification, corrected temporal evaluation and controlled
ablations are required before stronger generalisation or mechanical-stress claims.''')
availability = grab(r'All paths are relative to the project root.', r'\begin{thebibliography}')
availability = 'All paths are relative to the project root.' + availability
availability = availability.split(r'The accompanying \code{build_report.py}',1)[0]
change(r'''\placeholder{Repository/DOI. Map each figure and table to its script and generated
array, e.g.\\ \texttt{dhm\_dataset2\_pipeline.py} and \texttt{build\_source\_of\_truth.py}.}''', availability + r'''
Saved metric-file locations are listed in the internal evidence references below.
The nine original PNG files are copied without modification; \code{integration_audit.json}
records their provenance and hashes. The 6~October audit verified 100 prepared-input and
15 model-source hashes, reproduced pooled test metrics and rebuilt four raw acquisitions;
this is traceability for the checked files, not independent physical validation~\citep{audit}.
\placeholder{The team must provide a public repository/DOI and source arrays for retained
optical tables and the physical/GRU contribution before submission.}''')
# Preserve contributions as the contributor supplied them; do not invent agreements.
change(r'\bibliographystyle{unsrtnat}'+'\n'+r'\bibliography{references}', r'''% Project records below support the inserted numerical evidence.
% External literature has not been supplied; do not treat this as a finished bibliography.
''' + block(r'\begin{thebibliography}{10}', r'\end{thebibliography}').replace(grab(r'\bibitem{companion}',r'\bibitem{e1}'), '').replace(r'\bibitem{companion}', '') + '\n' + r'\end{thebibliography}')
change(r'\placeholder{Per-condition results, all mask QC panels, overview images.}', r'''The original 10~V inference comparisons for every mode are included in
\cref{sec:spatial-results}. The following source-status notes prevent exploratory outputs
from being interpreted as independent experiments or mechanistic validation.
\begin{itemize}
\item Experiment 1 detector windows are historical selections, not verified physical M1--M5 identities.
\item Experiment 2's unseeded subsampling and all-M1 saved UMAP labels require correction before reproducibility or clustering claims.
\item Experiment 3 electrical sensitivities vary by 0.46--3.11\,\%, and do not establish optical linearity.
\item Experiment 4 FFT bins describe a demodulated receiver envelope. Slow trends do not prove heating, and voltage-trend correlation does not prove modal coupling.
\item Experiment 5's autoencoder sees the optical target and is a reconstruction diagnostic, not an electrical predictor.
\item Experiment 6 uses stored acquisition masks. Selected inference angles are chosen retrospectively from the measured cycle, and no physical lateral scale is provided.
\end{itemize}
\placeholder{Additional optical mask-QC panels, repeat-level fit evidence and anomalous-condition handling remain with the optical contributor.}''')
paper = paper.replace(r'\subsection{Learned models}',r'\subsection{Learned spatial models}')
paper = paper.replace("The companion's absolute neural per-mode scores are not repeated.",
                      'Absolute whole-cycle scores are given in the per-mode table below.')
paper = paper.replace(r'\subsubsection{Response scaling, fluctuations and drift}',
                      r'\paragraph{Response scaling, fluctuations and drift.}')
for title in ['Mode and voltage classification', 'Spectrum of the receiver envelope',
              'Cross-mode correlation', 'Inverse estimation of voltage',
              'Prediction of second-half recording statistics']:
    paper = paper.replace('\\subsubsection{'+title+'}', '\\paragraph{'+title+'.}\n')
paper = paper.replace('These descriptive calculations were made for this report','These descriptive calculations were made from saved summaries')
paper = paper.replace('for this document','for this integration')
paper = paper.replace('in the companion report','in the optical analysis')
paper = paper.replace('Table~\\ref{tab:baseline}',r'Table~\ref{tab:benchmark}')
paper = paper.replace(r'\placeholder{Replace.}',
                      r'\placeholder{Optical curve and fit evidence to be supplied by the contributor.}')
# Keep each results block's figures/tables with that experiment.
results_start=paper.index(r'\section{Results}')
results_end=paper.index(r'\section{Discussion}')
results_block=paper[results_start:results_end]
results_block=re.sub(r'(\\sub(?:sub)?section\{)',r'\\FloatBarrier\n\1',results_block)
results_block=results_block.replace(r'\clearpage'+'\n'+r'\FloatBarrier'+'\n'+r'\subsubsection{Measured and predicted phase maps}',
                                    r'\FloatBarrier'+'\n'+r'\subsubsection{Measured and predicted phase maps}')
paper=paper[:results_start]+results_block+paper[results_end:]
# Let the bibliography follow the back matter naturally to avoid an almost-empty
# page after restoring the original short discussion and conclusion.
paper=paper.replace(r'\begin{appendices}',r'\clearpage'+'\n'+r'\begin{appendices}')
paper=re.sub(r'\\begin\{table\}\[(?:t|h|htbp)\]',r'\\begin{table}[H]',paper)
paper=re.sub(r'\\begin\{figure\}\[(?:t|htbp)\]',r'\\begin{figure}[H]',paper)
# User-protected sections: restore their complete original LaTeX blocks after all
# integration and formatting operations. These checks also apply to regeneration.
protected_boundaries = {
    'abstract': (r'\begin{abstract}', r'\end{abstract}', True),
    'introduction': (r'\section{Introduction}', r'\section{Background and Related Work}', False),
    'discussion': (r'\section{Discussion}', r'\section{Conclusion}', False),
    'conclusion': (r'\section{Conclusion}', r'\section*{Data and Code Availability}', False),
}
protected_checks = {}
for name, (start, end, inclusive) in protected_boundaries.items():
    original_start = original.index(start)
    original_end = original.index(end, original_start) + (len(end) if inclusive else 0)
    original_block = original[original_start:original_end]
    current_start = paper.index(start)
    current_end = paper.index(end, current_start) + (len(end) if inclusive else 0)
    paper = paper[:current_start] + original_block + paper[current_end:]
    assert paper[paper.index(start):paper.index(end, paper.index(start)) + (len(end) if inclusive else 0)] == original_block
    protected_checks[name] = {'matches_teammate_original': True,
                              'sha256_normalized_newlines': hashlib.sha256(original_block.encode('utf-8')).hexdigest()}
# Keep the original introduction's citation keys; entries explicitly mark the
# missing literature instead of inventing external sources or altering its text.
pending_literature = r'''
\bibitem{placeholder_pmut_review}
\placeholder{PMUT review reference: to be supplied by the team.}
\bibitem{placeholder_dhm}
\placeholder{DHM reference: to be supplied by the team.}
\bibitem{placeholder_stroboscopic}
\placeholder{Stroboscopic measurement reference: to be supplied by the team.}
'''
paper=paper.replace(r'\end{thebibliography}',pending_literature+'\n'+r'\end{thebibliography}')
assert 'tab:baseline' not in paper
assert 'companion}' not in paper
assert '@@' not in paper
labels = re.findall(r'\\label\{([^}]+)\}',paper)
assert len(labels)==len(set(labels)), 'Duplicate labels'
refs=[]
for group in re.findall(r'\\(?:[cC]ref|ref)\{([^}]+)\}',paper): refs.extend(group.split(','))
assert set(refs)<=set(labels), set(refs)-set(labels)
(HERE/'main.tex').write_text(paper, encoding='utf-8')
shutil.copytree(OLD/'figures', HERE/'figures', dirs_exist_ok=True)
audit=json.loads((OLD/'evidence_audit.json').read_text())
changed_sources=[p for p,h in audit['source_hashes'].items()
                 if hashlib.sha256((ROOT/p).read_bytes()).hexdigest()!=h]
assert not changed_sources, changed_sources
audit.update({'integration_date':'2026-10-13','teammate_input_sha256':hashlib.sha256(ATTACHMENT.read_bytes()).hexdigest(),
              'prior_report_sha256':hashlib.sha256((OLD/'PMUT_Complementary_Experiments.tex').read_bytes()).hexdigest(),
              'model_retrained_for_document':False,'retained_optical_values':'Supplied draft; provisional, not recomputed',
              'bibliography_status':'Internal evidence references supplied; external literature pending',
              'saved_evidence_hashes_rechecked_2026_10_13':True,
              'protected_original_sections':protected_checks,
              'remaining_placeholders':re.findall(r'\\placeholder\{([^}]+)\}',paper)})
(HERE/'integration_audit.json').write_text(json.dumps(audit,indent=2), encoding='utf-8')
print(json.dumps({'source':str(HERE/'main.tex'),'labels':len(labels),'original_pngs':len(list((HERE/'figures').glob('*.png'))),'pending_fields':len(audit['remaining_placeholders'])},indent=2))
