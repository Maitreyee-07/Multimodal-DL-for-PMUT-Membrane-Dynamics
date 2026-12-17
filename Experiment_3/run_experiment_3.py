"""
Experiment 3 (v2): Cross-Voltage Prediction & Hidden Signal Extraction
=======================================================================
Dataset 3 contains TIME-DOMAIN recordings of the PMUT's amplitude response
at each of 5 resonant modes, driven at 10 different voltages (1V-10V).

Each file has ~13,492 time-points per voltage sweep (60 seconds at ~225 Hz
sampling rate). The previous version of this script incorrectly treated every
single time-sample as an independent data point. This version:

1. Properly aggregates the time-domain data into per-voltage statistics
   (mean amplitude, standard deviation, min, max).
2. Extracts HIDDEN features: temporal noise (std), signal stability, SNR.
3. Trains cross-voltage extrapolation models (train on 1V-8V, test on 9V-10V).
4. Generates clear, interpretable, color-coded plots.
"""

import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from pathlib import Path
from scipy import stats
import re

# Machine Learning
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.pipeline import make_pipeline

# ============================================================
# PATHS
# ============================================================
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "Dataset" / "Electrical_Dataset" / "Dataset_3_Processed"
OUT_DIR = ROOT_DIR / "Paper3_Results" / "experiment_3"

plt.style.use('dark_background')
MODE_COLORS = {
    'M1': '#FF6B6B',   # Coral Red
    'M2': '#4ECDC4',   # Teal
    'M3': '#45B7D1',   # Sky Blue
    'M4': '#96CEB4',   # Sage Green
    'M5': '#FFEAA7',   # Soft Yellow
}
MODE_FREQS = {
    'M1': '482.51 kHz',
    'M2': '1.006 MHz',
    'M3': '1.846 MHz',
    'M4': '1.882 MHz',
    'M5': '2.283 MHz',
}

# ============================================================
# 1. DATA LOADING & PROPER AGGREGATION
# ============================================================
def load_and_aggregate():
    """
    Load raw time-domain data and aggregate into per-voltage statistics.
    Each voltage sweep has ~13,492 time-samples. We extract:
      - Mean Amplitude (the signal strength)
      - Std Amplitude  (the temporal noise / jitter)
      - Min / Max      (the amplitude envelope)
      - SNR            (Signal-to-Noise Ratio = mean / std)
    """
    print("=" * 60)
    print("LOADING & AGGREGATING DATASET 3")
    print("=" * 60)
    
    agg_records = []
    
    for file in sorted(DATA_DIR.glob("*.xlsx")):
        mode_match = re.search(r'Resonant Freq (\d+)', file.name)
        mode = f"M{mode_match.group(1)}" if mode_match else "Unknown"
        print(f"  [{mode}] Reading {file.name}...")
        
        df = pd.read_excel(file, sheet_name=1)
        
        # Identify columns
        amp_col = [c for c in df.columns if 'amp' in c.lower()][0]
        volt_col = [c for c in df.columns if 'volt' in c.lower()][0]
        time_col = [c for c in df.columns if 'time' in c.lower()][0]
        
        # Aggregate per voltage level
        for voltage, group in df.groupby(volt_col):
            amp_values = group[amp_col].values * 1000.0  # Convert V -> mV
            time_values = group[time_col].values
            
            mean_amp = np.mean(amp_values)
            std_amp = np.std(amp_values)
            min_amp = np.min(amp_values)
            max_amp = np.max(amp_values)
            snr = mean_amp / std_amp if std_amp > 0 else 0
            n_samples = len(amp_values)
            
            # Linear regression on time vs amplitude to detect drift
            slope, intercept, r_val, p_val, std_err = stats.linregress(time_values, amp_values)
            
            agg_records.append({
                'Mode': mode,
                'Voltage': int(voltage),
                'Mean_Amplitude_mV': mean_amp,
                'Std_Amplitude_mV': std_amp,
                'Min_Amplitude_mV': min_amp,
                'Max_Amplitude_mV': max_amp,
                'SNR': snr,
                'Temporal_Drift_Slope': slope,  # mV per second
                'Drift_R2': r_val**2,
                'N_Samples': n_samples,
            })
    
    if not agg_records:
        raise FileNotFoundError(f"No Dataset 3 workbooks found in {DATA_DIR}")
    agg_df = pd.DataFrame(agg_records)
    print(f"\n  Aggregated into {len(agg_df)} rows (5 modes x 10 voltages)")
    return agg_df

# ============================================================
# 2. EDA PLOTS (Color-coded, interpretable)
# ============================================================
def plot_eda(df):
    print("\nGenerating EDA Plots...")
    
    # --- PLOT 1: Voltage vs Mean Amplitude (per mode, color-coded) ---
    fig, ax = plt.subplots(figsize=(10, 6))
    for mode in sorted(df['Mode'].unique()):
        mode_df = df[df['Mode'] == mode].sort_values('Voltage')
        ax.plot(mode_df['Voltage'], mode_df['Mean_Amplitude_mV'], 'o-', 
                color=MODE_COLORS[mode], linewidth=2.5, markersize=8, 
                label=f"{mode} ({MODE_FREQS[mode]})")
        # Error bars showing std (noise envelope)
        ax.fill_between(mode_df['Voltage'],
                         mode_df['Mean_Amplitude_mV'] - mode_df['Std_Amplitude_mV'],
                         mode_df['Mean_Amplitude_mV'] + mode_df['Std_Amplitude_mV'],
                         color=MODE_COLORS[mode], alpha=0.15)
    
    ax.axvline(x=8.5, color='white', linestyle='--', alpha=0.5, label='Train/Test Split')
    ax.set_xlabel("Drive Voltage (V)", fontsize=13)
    ax.set_ylabel("Mean Amplitude (mV)", fontsize=13)
    ax.set_title("Voltage vs Amplitude Scaling (with Noise Envelope)", fontsize=14)
    ax.legend(fontsize=10)
    ax.set_xticks(range(1, 11))
    ax.grid(alpha=0.15)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "1_voltage_vs_amplitude_scaling.png", dpi=200)
    plt.close()
    
    # --- PLOT 2: Linearity Check (Amplitude / Voltage ratio) ---
    fig, ax = plt.subplots(figsize=(10, 6))
    for mode in sorted(df['Mode'].unique()):
        mode_df = df[df['Mode'] == mode].sort_values('Voltage')
        ratio = mode_df['Mean_Amplitude_mV'] / mode_df['Voltage']
        ax.plot(mode_df['Voltage'], ratio, 's-', color=MODE_COLORS[mode], 
                linewidth=2, markersize=7, label=f"{mode} ({MODE_FREQS[mode]})")
    
    ax.set_xlabel("Drive Voltage (V)", fontsize=13)
    ax.set_ylabel("Amplitude / Voltage (mV/V)", fontsize=13)
    ax.set_title("Linearity Check: Is the Scaling Truly Nonlinear?", fontsize=14)
    ax.legend(fontsize=10)
    ax.set_xticks(range(1, 11))
    ax.grid(alpha=0.15)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "2_linearity_check.png", dpi=200)
    plt.close()
    
    # --- PLOT 3: SNR vs Voltage (color-coded by mode) ---
    fig, ax = plt.subplots(figsize=(10, 6))
    for mode in sorted(df['Mode'].unique()):
        mode_df = df[df['Mode'] == mode].sort_values('Voltage')
        ax.plot(mode_df['Voltage'], mode_df['SNR'], 'D-', color=MODE_COLORS[mode], 
                linewidth=2, markersize=7, label=f"{mode}")
    
    ax.set_xlabel("Drive Voltage (V)", fontsize=13)
    ax.set_ylabel("Signal-to-Noise Ratio (SNR)", fontsize=13)
    ax.set_title("Signal Quality: SNR Improves with Higher Drive Voltage", fontsize=14)
    ax.legend(fontsize=10)
    ax.set_xticks(range(1, 11))
    ax.grid(alpha=0.15)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "3_snr_vs_voltage.png", dpi=200)
    plt.close()
    
    # --- PLOT 4: Temporal Noise (Std) vs Voltage (color-coded by mode) ---
    fig, ax = plt.subplots(figsize=(10, 6))
    for mode in sorted(df['Mode'].unique()):
        mode_df = df[df['Mode'] == mode].sort_values('Voltage')
        ax.plot(mode_df['Voltage'], mode_df['Std_Amplitude_mV'], '^-', 
                color=MODE_COLORS[mode], linewidth=2, markersize=7, label=f"{mode}")
    
    ax.set_xlabel("Drive Voltage (V)", fontsize=13)
    ax.set_ylabel("Temporal Noise / Jitter (mV)", fontsize=13)
    ax.set_title("Hidden Feature: Noise Grows with Voltage (Nonlinear for Some Modes)", fontsize=14)
    ax.legend(fontsize=10)
    ax.set_xticks(range(1, 11))
    ax.grid(alpha=0.15)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "4_noise_vs_voltage.png", dpi=200)
    plt.close()
    
    # --- PLOT 5: Temporal Drift Rate (slope) per mode per voltage ---
    fig, ax = plt.subplots(figsize=(10, 6))
    for mode in sorted(df['Mode'].unique()):
        mode_df = df[df['Mode'] == mode].sort_values('Voltage')
        ax.plot(mode_df['Voltage'], mode_df['Temporal_Drift_Slope'] * 1000, 'v-', 
                color=MODE_COLORS[mode], linewidth=2, markersize=7, label=f"{mode}")
    
    ax.axhline(y=0, color='white', linestyle=':', alpha=0.3)
    ax.set_xlabel("Drive Voltage (V)", fontsize=13)
    ax.set_ylabel("Temporal Drift Rate (uV/s)", fontsize=13)
    ax.set_title("Hidden Feature: Amplitude Drift Over 60s Recording Window", fontsize=14)
    ax.legend(fontsize=10)
    ax.set_xticks(range(1, 11))
    ax.grid(alpha=0.15)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "5_temporal_drift.png", dpi=200)
    plt.close()
    
    # --- PLOT 6: Heatmap of Mean Amplitude (Mode x Voltage) ---
    pivot = df.pivot(index='Mode', columns='Voltage', values='Mean_Amplitude_mV')
    fig, ax = plt.subplots(figsize=(12, 4))
    sns.heatmap(pivot, annot=True, fmt='.1f', cmap='magma', linewidths=0.5, ax=ax,
                cbar_kws={'label': 'Mean Amplitude (mV)'})
    ax.set_title("Amplitude Heatmap: Mode x Voltage", fontsize=14)
    ax.set_ylabel("Resonant Mode")
    ax.set_xlabel("Drive Voltage (V)")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "6_amplitude_heatmap.png", dpi=200)
    plt.close()
    
    # --- PLOT 7: Heatmap of SNR (Mode x Voltage) ---
    pivot_snr = df.pivot(index='Mode', columns='Voltage', values='SNR')
    fig, ax = plt.subplots(figsize=(12, 4))
    sns.heatmap(pivot_snr, annot=True, fmt='.1f', cmap='viridis', linewidths=0.5, ax=ax,
                cbar_kws={'label': 'SNR'})
    ax.set_title("Signal-to-Noise Ratio Heatmap: Mode x Voltage", fontsize=14)
    ax.set_ylabel("Resonant Mode")
    ax.set_xlabel("Drive Voltage (V)")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "7_snr_heatmap.png", dpi=200)
    plt.close()
    
    print("  Saved 7 EDA plots.")

# ============================================================
# 3. MODEL TRAINING & EXTRAPOLATION
# ============================================================
def train_and_extrapolate(df):
    print("\nTraining Cross-Voltage Extrapolation Models...")
    print("  Train: 1V-8V | Test: 9V-10V")
    
    train_df = df[df['Voltage'] <= 8].copy()
    test_df = df[df['Voltage'] > 8].copy()
    
    # Keep the original integer encoding for the historical comparators.
    modes = sorted(df['Mode'].unique())
    mode_map = {m: i for i, m in enumerate(modes)}
    train_df['Mode_Int'] = train_df['Mode'].map(mode_map)
    test_df['Mode_Int'] = test_df['Mode'].map(mode_map)
    
    X_train = train_df[['Voltage', 'Mode_Int']].values
    y_train = train_df['Mean_Amplitude_mV'].values
    
    X_test = test_df[['Voltage', 'Mode_Int']].values
    y_test = test_df['Mean_Amplitude_mV'].values
    
    models = {
        "Linear Regression": LinearRegression(),
        "Polynomial (Deg 2)": make_pipeline(PolynomialFeatures(2), LinearRegression()),
        "Polynomial (Deg 3)": make_pipeline(PolynomialFeatures(3), LinearRegression()),
        "Random Forest": RandomForestRegressor(n_estimators=200, max_depth=5, random_state=42),
        "MLP Neural Net": make_pipeline(StandardScaler(), 
                            MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=5000, random_state=42)),
    }
    
    results = []
    predictions = {}
    
    for name, model in models.items():
        model.fit(X_train, y_train)
        predictions[name] = model.predict(X_test)

    per_mode = np.empty(len(test_df), dtype=float)
    for mode in modes:
        train_mode = train_df.loc[train_df['Mode'] == mode]
        test_mask = test_df['Mode'] == mode
        baseline = LinearRegression().fit(train_mode[['Voltage']], train_mode['Mean_Amplitude_mV'])
        per_mode[test_mask.to_numpy()] = baseline.predict(test_df.loc[test_mask, ['Voltage']])
    predictions["Per-Mode Linear Regression"] = per_mode

    for name, y_pred in predictions.items():
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        results.append({
            "Model": name, 
            "RMSE (mV)": round(rmse, 3), 
            "MAE (mV)": round(mae, 3), 
            "R2": round(r2, 6)
        })
        print(f"    {name:25s} | RMSE: {rmse:7.3f} mV | MAE: {mae:7.3f} mV | R2: {r2:.6f}")
    
    results_df = pd.DataFrame(results)
    results_df.to_csv(OUT_DIR / "extrapolation_metrics.csv", index=False)
    test_df[['Mode', 'Voltage', 'Mean_Amplitude_mV']].assign(**predictions).to_csv(
        OUT_DIR / "extrapolation_predictions.csv", index=False
    )
    
    # --- PLOT 8: Extrapolation comparison (per-mode subplots) ---
    fig, axes = plt.subplots(1, 5, figsize=(22, 5), sharey=True)
    fig.suptitle("Cross-Voltage Extrapolation: Predicted (X) vs Actual (O) at 9V & 10V", fontsize=14)
    
    for idx, mode in enumerate(sorted(df['Mode'].unique())):
        ax = axes[idx]
        
        # Ground truth line (all voltages)
        mode_all = df[df['Mode'] == mode].sort_values('Voltage')
        ax.plot(mode_all['Voltage'], mode_all['Mean_Amplitude_mV'], 'o-', 
                color=MODE_COLORS[mode], linewidth=2, markersize=8, label='Actual', zorder=5)
        
        # Train/test split line
        ax.axvline(x=8.5, color='white', linestyle='--', alpha=0.3)
        ax.axvspan(8.5, 10.5, color='white', alpha=0.03)
        
        # Model predictions at 9V and 10V
        markers = ['s', 'D', '^', 'v', 'P', '*']
        colors_pred = ['#FF4444', '#44FF44', '#4444FF', '#FFAA00', '#FF44FF', '#4CE5FF']
        
        for m_idx, (name, y_pred) in enumerate(predictions.items()):
            test_mode_mask = test_df['Mode'] == mode
            pred_voltages = test_df[test_mode_mask]['Voltage'].values
            pred_amps = y_pred[test_mode_mask.values]
            
            ax.scatter(pred_voltages, pred_amps, marker=markers[m_idx], 
                      s=80, color=colors_pred[m_idx], edgecolors='white', linewidths=0.5,
                      label=name if idx == 0 else None, zorder=10)
        
        ax.set_title(f"{mode} ({MODE_FREQS[mode]})", fontsize=11, color=MODE_COLORS[mode])
        ax.set_xlabel("Voltage (V)")
        if idx == 0:
            ax.set_ylabel("Mean Amplitude (mV)")
        ax.set_xticks(range(1, 11))
        ax.grid(alpha=0.1)
    
    axes[0].legend(fontsize=7, loc='upper left')
    plt.tight_layout()
    plt.savefig(OUT_DIR / "8_extrapolation_per_mode.png", dpi=200)
    plt.close()
    
    # --- PLOT 9: Error bar chart (per model, per mode at 9V and 10V) ---
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    for v_idx, voltage in enumerate([9, 10]):
        ax = axes[v_idx]
        x_positions = np.arange(len(modes))
        width = 0.8 / len(predictions)
        
        for m_idx, (name, y_pred) in enumerate(predictions.items()):
            errors = []
            for mode in sorted(df['Mode'].unique()):
                mask = (test_df['Mode'] == mode) & (test_df['Voltage'] == voltage)
                if mask.sum() > 0:
                    actual = test_df[mask]['Mean_Amplitude_mV'].values[0]
                    predicted = y_pred[mask.values][0]
                    errors.append(abs(actual - predicted))
                else:
                    errors.append(0)
            
            ax.bar(x_positions + m_idx * width, errors, width, 
                   label=name if v_idx == 0 else None, alpha=0.85)
        
        ax.set_xlabel("Resonant Mode", fontsize=12)
        ax.set_ylabel("Absolute Error (mV)", fontsize=12)
        ax.set_title(f"Prediction Error at {voltage}V", fontsize=13)
        ax.set_xticks(x_positions + width * (len(predictions) - 1) / 2)
        ax.set_xticklabels([f"{m}\n{MODE_FREQS[m]}" for m in sorted(df['Mode'].unique())], fontsize=9)
        ax.grid(alpha=0.1, axis='y')
    
    axes[0].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "9_error_bars_per_mode.png", dpi=200)
    plt.close()
    
    print("  Saved extrapolation plots (8, 9).")

# ============================================================
# 4. MAIN
# ============================================================
def main():
    global DATA_DIR, OUT_DIR
    parser = argparse.ArgumentParser(description="Experiment 3 voltage extrapolation")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--data-dir", type=Path, default=DATA_DIR)
    source.add_argument("--aggregated-csv", type=Path, help="Reuse a saved 50-condition table")
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    DATA_DIR, OUT_DIR = args.data_dir, args.output_dir

    print("=" * 60)
    print("EXPERIMENT 3 (v2): Cross-Voltage Prediction")
    print("=" * 60)
    
    try:
        df = pd.read_csv(args.aggregated_csv) if args.aggregated_csv else load_and_aggregate()
    except FileNotFoundError as error:
        parser.error(str(error))
    expected = {(mode, voltage) for mode in MODE_COLORS for voltage in range(1, 11)}
    if len(df) != len(expected) or set(zip(df['Mode'], df['Voltage'])) != expected:
        parser.error("Expected one condition for each mode M1–M5 at 1–10 V")
    
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    table_path = OUT_DIR / "aggregated_statistics.csv"
    if not args.aggregated_csv or table_path.resolve() != args.aggregated_csv.resolve():
        df.to_csv(table_path, index=False)
    print(f"  Condition statistics: {table_path}")
    
    plot_eda(df)
    train_and_extrapolate(df)
    
    print("\n" + "=" * 60)
    print("EXPERIMENT 3 COMPLETED SUCCESSFULLY!")
    print(f"All outputs saved to: {OUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
