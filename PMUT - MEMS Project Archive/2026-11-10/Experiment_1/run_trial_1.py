import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.signal import find_peaks, savgol_filter
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error, r2_score

# Define paths
PROJECT_ROOT = Path(r"c:\Users\jaygo\Desktop\DESKTOP\PMUT - MEMS Project")
DATA_PATH = PROJECT_ROOT / "Dataset" / "Electrical_Dataset" / "Dataset_1" / "PMUT_HF2LI_TxRx_Air_10V_100kHz_3MHz_clean.xlsx"
OUTPUT_DIR = PROJECT_ROOT / "Experiment_1" / "result" / "trial_1"

# Create the output directory if it doesn't exist
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

plt.style.use('dark_background')

def main():
    print(f"Loading data from {DATA_PATH.name}...")
    
    # Load data
    df = pd.read_excel(DATA_PATH, sheet_name='All_Sweeps_Combined')

    # Use explicit column names (frequency is in kHz, amplitude is in mV)
    freq_col = 'frequency_kHz'
    amp_col = 'amplitude_mV'
    
    print(f"Using '{freq_col}' as Input (X) and '{amp_col}' as Target (Y)")
    print(f"Frequency range: {df[freq_col].min():.1f} kHz to {df[freq_col].max():.1f} kHz")
    print(f"Total rows: {df.shape[0]} ({df['chunk'].nunique()} sweeps × {df.groupby('chunk').size().iloc[0]} points each)")

    # =========================================================================
    # Plot 1: Full sweep (use only 1 sweep for a clean visualization)
    # =========================================================================
    df_single = df[df['chunk'] == 0].copy().reset_index(drop=True)
    
    plt.figure(figsize=(12, 4))
    plt.plot(df_single[freq_col], df_single[amp_col], color='cyan', alpha=0.8)
    plt.title("Single Sweep: 100 kHz – 3 MHz (5000 points of Chunk 1)")
    plt.xlabel("Frequency (kHz)")
    plt.ylabel("Amplitude (mV)")
    plt.savefig(OUTPUT_DIR / "full_sweep_plot.png", dpi=150)
    plt.close()
    print(f"Saved full_sweep_plot.png")

    # =========================================================================
    # Peak detection on a SINGLE sweep to find the 5 unique resonant modes
    # =========================================================================
    smoothed_amp = savgol_filter(df_single[amp_col], window_length=51, polyorder=3)
    peaks, properties = find_peaks(smoothed_amp, distance=100, prominence=np.max(smoothed_amp) * 0.05)

    # Get top 5 peaks sorted by frequency
    top_5_peaks = sorted(peaks[np.argsort(properties['prominences'])[-5:]])

    # Define the frequency windows around each mode (in kHz)
    window_half_width_khz = 30  # ±30 kHz around each peak
    mode_windows = []

    print("\nFound Resonant Modes (from single sweep):")
    for i, p in enumerate(top_5_peaks):
        f0_khz = df_single[freq_col].iloc[p]
        amp_val = df_single[amp_col].iloc[p]
        f_low = f0_khz - window_half_width_khz
        f_high = f0_khz + window_half_width_khz
        mode_windows.append((f_low, f_high))
        print(f"  M{i+1}: {f0_khz:.2f} kHz  (Amp: {amp_val:.2f} mV)  -> Window: [{f_low:.0f}, {f_high:.0f}] kHz")

    # =========================================================================
    # Apply the frequency windows to ALL 5 sweeps to build the subset
    # =========================================================================
    mask = pd.Series(False, index=df.index)
    for f_low, f_high in mode_windows:
        mask |= (df[freq_col] >= f_low) & (df[freq_col] <= f_high)

    df_subset = df[mask].copy()

    print(f"\nOriginal Dataset Size: {len(df)} points (5 sweeps)")
    print(f"Subset Dataset Size:  {len(df_subset)} points (5 modes × 5 sweeps, background removed)")

    # =========================================================================
    # Model Training: Random Forest Regressor
    # =========================================================================
    X = df_subset[[freq_col]].values
    y = df_subset[amp_col].values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("\nTraining Random Forest Regressor on all 5 modes...")
    rf_model = RandomForestRegressor(n_estimators=200, max_depth=15, random_state=42)
    rf_model.fit(X_train, y_train)

    y_pred = rf_model.predict(X_test)
    rmse = root_mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    results_text = (
        f"Random Forest RMSE: {rmse:.4f} mV\n"
        f"Random Forest R² Score: {r2:.6f}\n"
    )
    print(results_text)
    
    # Save metrics
    with open(OUTPUT_DIR / "training_metrics.txt", "w") as f:
        f.write("Experiment 1 – Trial 1: Training Results\n")
        f.write("========================================\n\n")
        f.write(f"Input Feature (X): {freq_col}\n")
        f.write(f"Target Variable (Y): {amp_col}\n")
        f.write(f"Algorithm: RandomForestRegressor (n_estimators=200, max_depth=15)\n")
        f.write(f"Train/Test Split: 80/20, random_state=42\n\n")
        f.write(results_text)
        f.write(f"\nSubset size: {len(df_subset)} points (from {len(df)} total)\n")
        f.write(f"Mode windows (±{window_half_width_khz} kHz):\n")
        for i, (fl, fh) in enumerate(mode_windows):
            f.write(f"  M{i+1}: [{fl:.0f}, {fh:.0f}] kHz\n")

    # =========================================================================
    # Plot 2: ML Prediction vs Ground Truth (per-mode subplots)
    # =========================================================================
    fig, axes = plt.subplots(1, 5, figsize=(20, 5), sharey=True)
    fig.suptitle(f"ML Baseline: Predicting Amplitude from Frequency  (R² = {r2:.4f}, RMSE = {rmse:.2f} mV)", fontsize=14)

    for i, ((f_low, f_high), ax) in enumerate(zip(mode_windows, axes)):
        # Ground truth for this mode window (from single sweep for clarity)
        mode_mask = (df_single[freq_col] >= f_low) & (df_single[freq_col] <= f_high)
        mode_data = df_single[mode_mask]
        
        # Model prediction across this window
        X_mode = np.linspace(f_low, f_high, 500).reshape(-1, 1)
        y_mode_pred = rf_model.predict(X_mode)
        
        ax.scatter(mode_data[freq_col], mode_data[amp_col], color='white', s=8, alpha=0.6, label='Actual')
        ax.plot(X_mode, y_mode_pred, color='red', linewidth=2, label='RF Prediction')
        ax.set_title(f"Mode M{i+1}", fontsize=11)
        ax.set_xlabel("Freq (kHz)")
        if i == 0:
            ax.set_ylabel("Amplitude (mV)")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.2)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "ml_prediction_plot.png", dpi=150)
    plt.close()
    
    print(f"Saved ml_prediction_plot.png and training_metrics.txt to {OUTPUT_DIR.relative_to(PROJECT_ROOT)}")

if __name__ == "__main__":
    main()
