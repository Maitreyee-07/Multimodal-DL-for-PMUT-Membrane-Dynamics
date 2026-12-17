"""Render manuscript figures from the recorded November runs without model inference."""
from pathlib import Path
from collections import Counter
import csv
import json

import numpy as np
from figure_style import apply_style, save, SINGLE, DOUBLE, MODE_COLORS, MODEL_COLORS, plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
RESULTS = ROOT / "Paper3_Results"
RUN = RESULTS / "experiment_6_full_two_stage/2026-11-10_165020_760992/results"
RUN3 = RESULTS / "experiment_3/2026-11-10_164757_544114/results"
RUN4 = RESULTS / "experiment_4/2026-11-10_164829_510212/results"
HISTORICAL = RESULTS / "experiment_6_verify/2026-11-10_165009_355733/results"
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
apply_style()

e6 = json.loads((RUN / "metrics.json").read_text())
history = json.loads((RUN / "training_history.json").read_text())

def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))

stats = csv_rows(RUN3 / "aggregated_statistics.csv")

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
ax.text(.50,.025,'Measured optical targets are used during training and scoring.',
        ha='center',fontsize=11)
save(f,FIG/'architecture')

# Fig.2: target representation and the saved condition partition.
f,ax=canvas()
ax.text(.01,.95,'A  Harmonic coefficients to dynamic phase',fontsize=16)
box(ax,(.02,.70),.27,.14,'Six maps at 100 x 100\nC1, S1, C2, S2, C3, S3')
box(ax,(.40,.70),.24,.14,'Sum cosine / sine\nharmonics k = 1, 2, 3')
box(ax,(.75,.70),.22,.14,'64 phase positions\ndynamic phase (rad)')
arrow(ax,(.30,.77),(.39,.77));arrow(ax,(.65,.77),(.74,.77))
ax.text(.50,.61,'The rendered output is dynamic optical phase in radians.',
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

# Pooled and per-mode comparison, including the historical rescore.
cycle_rmse = "measured_dynamic_circular_rmse_rad"
historical = next(
    row for row in csv_rows(HISTORICAL / "pooled_metrics.csv")
    if row["model"] == "neural" and row["split"] == "test"
)
kinds = ["voltage_frequency", "electrical_template", "voltage_template", "neural",
         "historical", "summaries"]
labels = ["Voltage/frequency ridge", "Electrical-magnitude template", "Voltage template",
          "Two-stage (November)", "Two-stage (historical)", "Electrical-summary ridge"]
scores = {kind: results["aggregate_metrics"]["test"][cycle_rmse]
          for kind, results in e6["baselines"].items()}
scores["neural"] = e6["aggregate_metrics"]["test"][cycle_rmse]
scores["historical"] = float(historical[cycle_rmse])
colors = {**MODEL_COLORS, "historical": "#9AB6C7"}

fig, (ax, by_mode) = plt.subplots(2, 1, figsize=DOUBLE, layout="constrained")
y = np.arange(len(kinds))
ax.barh(y, [scores[kind] for kind in kinds], color=[colors[kind] for kind in kinds],
        height=0.64, zorder=3)
ax.set_yticks(y, labels, fontsize=12)
ax.invert_yaxis()
ax.set(xlim=(0, 1.02), xlabel="Pooled circular RMSE (rad)")
for row, kind in enumerate(kinds):
    ax.text(scores[kind] + 0.013, row, f"{scores[kind]:.4f}", va="center")
panel(ax, "A")

modes = list(MODE_COLORS)
x = np.arange(len(modes))
ridge_metrics = e6["baselines"]["voltage_frequency"]["per_mode_metrics"]["test"]
for key, results, shift, name in [
    ("voltage_frequency", ridge_metrics, -0.17, "Voltage/frequency ridge"),
    ("neural", e6["per_mode_metrics"]["test"], 0.17, "Two-stage (November)"),
]:
    by_mode.bar(x + shift, [results[mode][cycle_rmse] for mode in modes], 0.34,
                label=name, color=colors[key], zorder=3)
by_mode.set_xticks(x, modes)
by_mode.set(ylim=(0, 1.27), ylabel="Circular RMSE (rad)")
by_mode.legend(loc="lower center", ncol=2, bbox_to_anchor=(0.5, 1.01))
panel(by_mode, "B")
save(fig, FIG / "matched_comparison")


def wrap_phase(phase):
    return np.angle(np.exp(1j * np.asarray(phase, dtype=np.float64)))


# Graphical abstract using one held-out acquisition and the five-mode test scores.
condition = "M4_10V"
prepared = ROOT / "Experiment_6/Data/phase_only_registered_v1"
with np.load(prepared / f"{condition}_electrical.npz", allow_pickle=False) as electrical:
    detuning = electrical["detuning_hz"] / 1000
    quadratures = electrical["sweep_xy"].mean(axis=0)
    quadratures /= np.max(np.abs(quadratures))

with np.load(RUN / "predictions" / f"{condition}_prediction.npz", allow_pickle=False) as archive, \
     np.load(RUN / "baselines" / f"voltage_frequency_{condition}_prediction.npz", allow_pickle=False) as ridge:
    index = int(archive["selected_phase_index"].item())
    angle = float(archive["phase_positions_rad"][index])
    harmonics = angle * np.arange(1, 4)
    weights = np.column_stack((np.cos(harmonics), np.sin(harmonics))).ravel()
    frames = [archive["measured_dynamic_cycle"][index],
              np.einsum("h,hij->ij", weights, ridge["predicted_coefficients"]),
              archive["predicted_dynamic_cycle"][index]]

fig = plt.figure(figsize=(13.4, 5.2), facecolor="white")
diagram = fig.add_axes([0, 0, 1, 1])
diagram.set(xlim=(0, 1), ylim=(0, 1))
diagram.axis("off")
diagram.text(.04, .92, "Electrical inputs", fontsize=20, color="#17324A")
diagram.text(.32, .92, "Phase prediction", fontsize=20, color="#17324A")
diagram.text(.62, .92, "Held-out test at 10 V", fontsize=20, color="#17324A")
for left, right in ((.04, .25), (.32, .57), (.62, .96)):
    diagram.plot([left, right], [.87, .87], color="#DDE2E6", lw=1.3)

sweep = fig.add_axes([.073, .47, .174, .27])
for channel, values, color in zip(("X", "Y"), quadratures, ("#0072B2", "#D55E00")):
    sweep.plot(detuning, values, label=channel, lw=1.8, color=color)
sweep.set_xlabel("Detuning (kHz)", fontsize=14, labelpad=5)
sweep.set_ylabel("Normalised signal", fontsize=14, labelpad=7)
sweep.tick_params(labelsize=11, length=3)
sweep.legend(loc="lower center", bbox_to_anchor=(.5, 1.01), ncol=2, fontsize=14)
diagram.text(.04, .30, "5 modes × 10 drive settings", fontsize=15)
diagram.text(.04, .23, "Train 1–8 V · Validate 9 V", fontsize=14, fontweight="normal")
diagram.text(.04, .16, "Example sweep from M4 at 10 V", fontsize=12, fontweight="normal")

arrow(diagram, (.263, .61), (.308, .61))
box(diagram, (.33, .62), .23, .13, "Per-mode ridge\nVoltage + frequency",
    color="#EDF0F2", fontsize=14)
box(diagram, (.33, .39), .23, .15, "Two-stage network\nX/Y sweep + scalar inputs",
    fontsize=14)
diagram.text(.445, .28, "Both predict six harmonic maps", ha="center", fontsize=14)
diagram.text(.445, .20, "DHM supplies optical targets", ha="center", fontsize=13,
             fontweight="normal")
arrow(diagram, (.572, .61), (.611, .61))

diagram.text(.62, .823, f"M4 example at {np.degrees(angle):.0f}°", fontsize=14)
for left, title, frame in zip((.62, .737, .854), ("Measured DHM", "Ridge", "Two-stage"), frames):
    phase_ax = fig.add_axes([left, .49, .105, .28])
    phase_image = phase_ax.imshow(wrap_phase(frame), cmap="twilight", vmin=-np.pi, vmax=np.pi,
                                  interpolation="nearest")
    phase_ax.set_title(title, fontsize=12, fontweight="bold", pad=4)
    phase_ax.axis("off")
cax = fig.add_axes([.691, .446, .22, .025])
cbar = fig.colorbar(phase_image, cax=cax, orientation="horizontal")
cbar.set_ticks([-np.pi, 0, np.pi], labels=["−π", "0", "π"])
cbar.ax.tick_params(labelsize=10, length=2)
cbar.set_label("Phase (rad)", fontsize=11, labelpad=1)

diagram.text(.62, .305, "Pooled circular RMSE across all five modes", fontsize=13)
for y, key, label in ((.21, "voltage_frequency", "Ridge"), (.125, "neural", "Two-stage")):
    diagram.text(.62, y, label, va="center", fontsize=13)
    width = .17 * scores[key] / .75
    diagram.add_patch(Rectangle((.72, y - .02), width, .04, color=colors[key], lw=0))
    diagram.text(.73 + width, y, f"{scores[key]:.4f} rad", va="center", fontsize=12)

fig.savefig(FIG / "graphical_abstract.png", dpi=300, facecolor="white")
plt.close(fig)


def phase_panels(modes, name):
    """Render the archived ridge coefficients at the same angles as the network."""
    titles = ["Measured phase", "Network phase", "Network error", "Ridge phase", "Ridge error"]
    fig, axes = plt.subplots(len(modes), len(titles), squeeze=False,
                            figsize=(11.2, 2.35 * len(modes) + 0.85))
    fig.subplots_adjust(left=0.075, right=0.995, top=0.93, bottom=0.19 if len(modes)==2 else 0.15,
                        wspace=0.15, hspace=0.22)
    for row, mode in enumerate(modes):
        name_suffix = f"{mode}_10V_prediction.npz"
        with np.load(RUN / "predictions" / name_suffix, allow_pickle=False) as prediction, \
             np.load(RUN / "baselines" / f"voltage_frequency_{name_suffix}", allow_pickle=False) as ridge:
            index = int(prediction["selected_phase_index"].item())
            angles = prediction["phase_positions_rad"].astype(np.float64)
            measured = prediction["measured_dynamic_cycle"]
            network = prediction["predicted_dynamic_cycle"]
            mask = prediction["evaluation_mask"]
            assert measured.shape == network.shape == (64, 100, 100)
            assert mask.all() and np.array_equal(mask, ridge["evaluation_mask"])
            terms = np.outer(angles, np.arange(1, 4))
            weights = np.stack((np.cos(terms), np.sin(terms)), axis=2).reshape(len(angles), 6)
            ridge_cycle = np.einsum("th,hij->tij", weights, ridge["predicted_coefficients"])
            network_error = wrap_phase(network.astype(np.float64) - measured)
            ridge_error = wrap_phase(ridge_cycle.astype(np.float32).astype(np.float64) - measured)
            for error, expected in [(network_error, e6["per_mode_metrics"]["test"][mode][cycle_rmse]),
                                    (ridge_error, ridge_metrics[mode][cycle_rmse])]:
                np.testing.assert_allclose(np.sqrt(np.mean(error**2)), expected, rtol=2e-6)
            frames = (wrap_phase(measured[index]), wrap_phase(network[index]), network_error[index],
                      wrap_phase(ridge_cycle[index]), ridge_error[index])

        for col, (ax, frame, title) in enumerate(zip(axes[row], frames, titles)):
            error_col = col in (2, 4)
            im = ax.imshow(frame, cmap="coolwarm" if error_col else "twilight",
                           vmin=-np.pi, vmax=np.pi, interpolation="nearest")
            if error_col:
                error_image = im
            else:
                phase_image = im
            ax.grid(False)
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(title, fontsize=13, weight="bold", pad=7)
            if col == 0:
                ax.set_ylabel(f"{mode}\n{np.degrees(angles[index]):.1f}°", fontsize=13, labelpad=7)
    for image, left, caption in [(phase_image, 0.18, "Phase (rad)"),
                                 (error_image, 0.62, "Wrapped error (rad)")]:
        cax = fig.add_axes([left, 0.10 if len(modes)==2 else 0.08, 0.25, 0.023])
        colorbar = fig.colorbar(image, cax=cax, orientation="horizontal")
        colorbar.set_ticks([-np.pi, 0, np.pi], labels=["−π", "0", "π"])
        colorbar.ax.tick_params(labelsize=11, length=2)
        colorbar.set_label(caption, fontsize=12, labelpad=1)
    save(fig, FIG / name)


phase_panels(["M1", "M4"], "inference_main")
phase_panels(["M2", "M3", "M5"], "inference_additional")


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
box(ax,(.34,.49),.25,.13,'Mean X/Y sweep\nand 11 scalar features')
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


# Supporting recording diagnostics from the saved condition-level CSV files.
classification = csv_rows(RUN4 / "test1_classification_predictions.csv")
spectral = csv_rows(RUN4 / "test2_spectral_sensitivity.csv")
inverse = csv_rows(RUN4 / "test4_voltage_estimation_predictions.csv")

fig = plt.figure(figsize=DOUBLE, layout="constrained")
grid = fig.add_gridspec(2, 2, height_ratios=[1, 1.04])
ax = fig.add_subplot(grid[0, 0])
counts = Counter((r["Mode"], r["Predicted_Mode"]) for r in classification)
confusion = np.array([[counts[a, b] for b in modes] for a in modes])
ax.imshow(confusion, cmap="Blues", vmin=0, vmax=10, interpolation="nearest")
for (i, j), count in np.ndenumerate(confusion):
    ax.text(j, i, str(count), ha="center", va="center", color="white" if count >= 6 else "black")
ax.set_xticks(np.arange(len(modes)), modes)
ax.set_yticks(np.arange(len(modes)), modes)
ax.set(xlabel="Predicted mode", ylabel="Recorded mode")
ax.grid(False)
panel(ax, "A")

ax = fig.add_subplot(grid[0, 1])
options = ["Mean removed", "Linear detrend", "Linear detrend + Hann"]
labels = ["Mean\nremoved", "Linear\ndetrend", "Linear detrend\n+ Hann"]
levels = [("1", "#0072B2"), ("2", "#009E73"), ("3", "#CC79A7"), ("4+", "#E69F00")]
bins = Counter((r["Processing"], r["Peak_Bin"] if int(r["Peak_Bin"]) < 4 else "4+")
               for r in spectral)
bottom = np.zeros(len(options))
for label, color in levels:
    values = [bins[option, label] for option in options]
    ax.bar(np.arange(len(options)), values, 0.64, bottom=bottom, label=label, color=color, zorder=3)
    bottom += values
ax.set_xticks(np.arange(len(options)), labels, fontsize=11)
ax.set(ylim=(0, 52), ylabel="Condition count")
ax.legend(title="Strongest PSD bin", loc="lower center", ncol=4, bbox_to_anchor=(0.5, 1.02))
panel(ax, "B")

ax = fig.add_subplot(grid[1, :])
ax.plot([0, 11], [0, 11], ls="--", color="#515A64", lw=1.5)
for mode, color in MODE_COLORS.items():
    rows = [r for r in inverse if r["Model"] == "MLP Neural Net" and r["Mode"] == mode]
    ax.scatter([float(r["Measured_Voltage_V"]) for r in rows],
               [float(r["Predicted_Voltage_V"]) for r in rows],
               color=color, s=56, label=mode, edgecolors="white", linewidths=0.5, zorder=3)
ax.set(xlim=(0.5, 10.7), ylim=(0.5, 10.7), xlabel="Recorded voltage label (V)",
       ylabel="Predicted voltage (V)")
ax.set_xticks(range(1, 11))
ax.legend(loc="lower center", ncol=5, bbox_to_anchor=(0.5, 1.01))
panel(ax, "C")
save(fig, FIG / "recording_diagnostics")

print(f"Rendered {len(list(FIG.glob('*.pdf')))} figures. Rechecked all 10 V network and ridge errors.")
