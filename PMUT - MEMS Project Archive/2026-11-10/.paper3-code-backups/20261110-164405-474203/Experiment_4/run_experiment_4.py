"""
Experiment 4: Advanced Electrical Analysis on Dataset 3
========================================================
5 Tests using Neural Networks and Polynomial Regression:

Test 1: Mode & Voltage Classification (Blind Identification)
Test 2: Spectral Analysis (FFT of Time-Domain Envelope)
Test 3: Cross-Mode Correlation & Prediction
Test 4: Inverse Problem - Voltage Estimation from Amplitude
Test 5: Time-Series Forecasting (First 30s -> Last 30s)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from pathlib import Path
from scipy import stats
from scipy.fft import fft, fftfreq
from scipy.stats import kurtosis, skew
import re
import warnings
warnings.filterwarnings('ignore')

# Machine Learning
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler, LabelEncoder
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.metrics import (mean_squared_error, r2_score, mean_absolute_error,
                             accuracy_score, classification_report, confusion_matrix)
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.pipeline import make_pipeline

# ============================================================
# PATHS
# ============================================================
ROOT_DIR = Path(r"c:\Users\jaygo\Desktop\DESKTOP\PMUT - MEMS Project")
DATA_DIR = ROOT_DIR / "Dataset" / "Electrical_Dataset" / "Dataset_3_Processed"
EXP_DIR = ROOT_DIR / "Experiment_4"
OUT_DIR = EXP_DIR / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.style.use('dark_background')
MODE_COLORS = {
    'M1': '#FF6B6B', 'M2': '#4ECDC4', 'M3': '#45B7D1',
    'M4': '#96CEB4', 'M5': '#FFEAA7',
}
MODE_FREQS = {
    'M1': '482.51 kHz', 'M2': '1.006 MHz', 'M3': '1.846 MHz',
    'M4': '1.882 MHz', 'M5': '2.283 MHz',
}

# ============================================================
# DATA LOADING
# ============================================================
def load_raw_data():
    """Load raw time-domain data, returning per-sweep dataframes."""
    print("=" * 60)
    print("LOADING RAW TIME-DOMAIN DATA")
    print("=" * 60)
    
    sweeps = []  # List of dicts with raw arrays
    
    for file in sorted(DATA_DIR.glob("*.xlsx")):
        mode_match = re.search(r'Resonant Freq (\d+)', file.name)
        mode = f"M{mode_match.group(1)}" if mode_match else "Unknown"
        print(f"  [{mode}] Reading {file.name}...")
        
        df = pd.read_excel(file, sheet_name=1)
        amp_col = [c for c in df.columns if 'amp' in c.lower()][0]
        volt_col = [c for c in df.columns if 'volt' in c.lower()][0]
        time_col = [c for c in df.columns if 'time' in c.lower()][0]
        
        for voltage, group in df.groupby(volt_col):
            amp_values = group[amp_col].values * 1000.0  # V -> mV
            time_values = group[time_col].values
            
            # Extract rich feature set from the time series
            mean_amp = np.mean(amp_values)
            std_amp = np.std(amp_values)
            min_amp = np.min(amp_values)
            max_amp = np.max(amp_values)
            snr = mean_amp / std_amp if std_amp > 0 else 0
            kurt = kurtosis(amp_values)
            skewness = skew(amp_values)
            
            # Temporal drift
            slope, _, r_val, _, _ = stats.linregress(time_values, amp_values)
            
            # FFT: dominant non-DC frequency
            n = len(amp_values)
            dt = np.abs(np.mean(np.diff(time_values)))
            yf = np.abs(fft(amp_values - mean_amp))[:n // 2]
            xf = fftfreq(n, dt)[:n // 2]
            # Skip DC (index 0), find dominant freq
            dominant_freq_idx = np.argmax(yf[1:]) + 1
            dominant_freq = xf[dominant_freq_idx]
            dominant_power = yf[dominant_freq_idx]
            
            # First half / second half stats (for forecasting test)
            half = len(amp_values) // 2
            first_half_mean = np.mean(amp_values[:half])
            second_half_mean = np.mean(amp_values[half:])
            first_half_std = np.std(amp_values[:half])
            second_half_std = np.std(amp_values[half:])
            
            sweeps.append({
                'Mode': mode, 'Voltage': int(voltage),
                'Mean_Amp': mean_amp, 'Std_Amp': std_amp,
                'Min_Amp': min_amp, 'Max_Amp': max_amp,
                'SNR': snr, 'Kurtosis': kurt, 'Skewness': skewness,
                'Drift_Slope': slope, 'Drift_R2': r_val**2,
                'Dominant_Freq_Hz': dominant_freq, 'Dominant_Power': dominant_power,
                'First_Half_Mean': first_half_mean, 'Second_Half_Mean': second_half_mean,
                'First_Half_Std': first_half_std, 'Second_Half_Std': second_half_std,
                'Raw_Amplitude': amp_values, 'Raw_Time': time_values,
            })
    
    print(f"  Loaded {len(sweeps)} sweeps (5 modes x 10 voltages)")
    return sweeps

# ============================================================
# TEST 1: MODE & VOLTAGE CLASSIFICATION
# ============================================================
def test1_classification(sweeps):
    print("\n" + "=" * 60)
    print("TEST 1: BLIND MODE & VOLTAGE CLASSIFICATION")
    print("=" * 60)
    
    # Build feature matrix from extracted statistics
    feature_cols = ['Mean_Amp', 'Std_Amp', 'SNR', 'Kurtosis', 'Skewness',
                    'Drift_Slope', 'Drift_R2', 'Dominant_Freq_Hz', 'Dominant_Power']
    
    X = np.array([[s[f] for f in feature_cols] for s in sweeps])
    y_mode = np.array([s['Mode'] for s in sweeps])
    y_voltage = np.array([s['Voltage'] for s in sweeps])
    
    # --- Mode Classification ---
    print("\n  [A] Mode Classification (which resonant mode?)")
    mode_clf = make_pipeline(StandardScaler(),
                             MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=5000, random_state=42))
    # Leave-One-Out cross validation (only 50 samples)
    y_mode_pred = cross_val_predict(mode_clf, X, y_mode, cv=LeaveOneOut())
    mode_acc = accuracy_score(y_mode, y_mode_pred)
    print(f"  Mode Classification Accuracy (LOO-CV): {mode_acc*100:.1f}%")
    print(classification_report(y_mode, y_mode_pred, zero_division=0))
    
    # Confusion matrix plot
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    cm_mode = confusion_matrix(y_mode, y_mode_pred, labels=sorted(set(y_mode)))
    sns.heatmap(cm_mode, annot=True, fmt='d', cmap='Blues', ax=axes[0],
                xticklabels=sorted(set(y_mode)), yticklabels=sorted(set(y_mode)))
    axes[0].set_title(f"Mode Classification (Accuracy: {mode_acc*100:.1f}%)", fontsize=13)
    axes[0].set_xlabel("Predicted Mode")
    axes[0].set_ylabel("True Mode")
    
    # --- Voltage Classification ---
    print("  [B] Voltage Classification (which drive voltage?)")
    volt_clf = make_pipeline(StandardScaler(),
                             MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=5000, random_state=42))
    y_volt_pred = cross_val_predict(volt_clf, X, y_voltage, cv=LeaveOneOut())
    volt_acc = accuracy_score(y_voltage, y_volt_pred)
    print(f"  Voltage Classification Accuracy (LOO-CV): {volt_acc*100:.1f}%")
    
    cm_volt = confusion_matrix(y_voltage, y_volt_pred, labels=sorted(set(y_voltage)))
    sns.heatmap(cm_volt, annot=True, fmt='d', cmap='Greens', ax=axes[1],
                xticklabels=sorted(set(y_voltage)), yticklabels=sorted(set(y_voltage)))
    axes[1].set_title(f"Voltage Classification (Accuracy: {volt_acc*100:.1f}%)", fontsize=13)
    axes[1].set_xlabel("Predicted Voltage (V)")
    axes[1].set_ylabel("True Voltage (V)")
    
    plt.tight_layout()
    plt.savefig(OUT_DIR / "1_classification_confusion.png", dpi=200)
    plt.close()
    
    return mode_acc, volt_acc

# ============================================================
# TEST 2: SPECTRAL ANALYSIS (FFT)
# ============================================================
def test2_spectral(sweeps):
    print("\n" + "=" * 60)
    print("TEST 2: SPECTRAL ANALYSIS (FFT OF TIME-DOMAIN ENVELOPE)")
    print("=" * 60)
    
    fig, axes = plt.subplots(2, 5, figsize=(24, 8))
    fig.suptitle("FFT Power Spectrum of Amplitude Envelope (Color = Voltage)", fontsize=14)
    
    voltage_cmap = plt.cm.plasma
    
    for m_idx, mode in enumerate(sorted(MODE_COLORS.keys())):
        mode_sweeps = [s for s in sweeps if s['Mode'] == mode]
        
        for s in mode_sweeps:
            amp = s['Raw_Amplitude']
            time = s['Raw_Time']
            n = len(amp)
            dt = np.abs(np.mean(np.diff(time)))
            
            yf = np.abs(fft(amp - s['Mean_Amp']))[:n // 2]
            xf = fftfreq(n, dt)[:n // 2]
            
            color = voltage_cmap(s['Voltage'] / 10.0)
            
            # Full spectrum (top row)
            axes[0, m_idx].plot(xf[1:200], yf[1:200], alpha=0.7, color=color, linewidth=0.8)
            # Low frequency zoom (bottom row)
            axes[1, m_idx].plot(xf[1:50], yf[1:50], alpha=0.7, color=color, linewidth=1.2)
        
        axes[0, m_idx].set_title(f"{mode} ({MODE_FREQS[mode]})", color=MODE_COLORS[mode], fontsize=11)
        axes[0, m_idx].set_xlabel("Frequency (Hz)")
        axes[1, m_idx].set_xlabel("Frequency (Hz)")
        if m_idx == 0:
            axes[0, m_idx].set_ylabel("FFT Power")
            axes[1, m_idx].set_ylabel("FFT Power (Zoomed)")
        axes[0, m_idx].grid(alpha=0.1)
        axes[1, m_idx].grid(alpha=0.1)
    
    # Add colorbar for voltage
    sm = plt.cm.ScalarMappable(cmap=voltage_cmap, norm=plt.Normalize(1, 10))
    sm.set_array([])
    fig.colorbar(sm, ax=axes, label="Drive Voltage (V)", shrink=0.6)
    
    plt.tight_layout()
    plt.savefig(OUT_DIR / "2_fft_spectral_analysis.png", dpi=200)
    plt.close()
    
    # Dominant frequency table
    print("\n  Dominant Non-DC Frequency per Mode & Voltage:")
    print(f"  {'Mode':<6} {'Voltage':<9} {'Dom. Freq (Hz)':<16} {'Power':<12}")
    for s in sweeps:
        print(f"  {s['Mode']:<6} {s['Voltage']:<9} {s['Dominant_Freq_Hz']:<16.4f} {s['Dominant_Power']:<12.4f}")

# ============================================================
# TEST 3: CROSS-MODE CORRELATION & PREDICTION
# ============================================================
def test3_cross_mode(sweeps):
    print("\n" + "=" * 60)
    print("TEST 3: CROSS-MODE CORRELATION & PREDICTION")
    print("=" * 60)
    
    # Build a matrix: rows = voltages, columns = mode amplitudes
    modes = sorted(MODE_COLORS.keys())
    voltages = sorted(set(s['Voltage'] for s in sweeps))
    
    amp_matrix = np.zeros((len(voltages), len(modes)))
    for s in sweeps:
        v_idx = voltages.index(s['Voltage'])
        m_idx = modes.index(s['Mode'])
        amp_matrix[v_idx, m_idx] = s['Mean_Amp']
    
    amp_df = pd.DataFrame(amp_matrix, index=voltages, columns=modes)
    
    # Correlation matrix
    corr = amp_df.corr()
    print("\n  Pearson Correlation Matrix (Mode Amplitudes):")
    print(corr.to_string())
    
    fig, axes = plt.subplots(1, 3, figsize=(20, 5))
    
    # Plot 1: Correlation heatmap
    sns.heatmap(corr, annot=True, fmt='.4f', cmap='coolwarm', vmin=0.99, vmax=1.0,
                ax=axes[0], linewidths=0.5)
    axes[0].set_title("Cross-Mode Correlation Matrix", fontsize=12)
    
    # Plot 2: Predict M2 from M1 (Polynomial + MLP)
    X_m1 = amp_df['M1'].values.reshape(-1, 1)
    y_m2 = amp_df['M2'].values
    
    # Polynomial Regression
    poly_model = make_pipeline(PolynomialFeatures(2), LinearRegression())
    poly_model.fit(X_m1, y_m2)
    y_poly = poly_model.predict(X_m1)
    poly_r2 = r2_score(y_m2, y_poly)
    
    # MLP
    mlp_model = make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(32,), max_iter=5000, random_state=42))
    mlp_model.fit(X_m1, y_m2)
    y_mlp = mlp_model.predict(X_m1)
    mlp_r2 = r2_score(y_m2, y_mlp)
    
    X_smooth = np.linspace(X_m1.min(), X_m1.max(), 100).reshape(-1, 1)
    
    axes[1].scatter(X_m1, y_m2, color='white', s=80, zorder=5, label='Actual')
    axes[1].plot(X_smooth, poly_model.predict(X_smooth), '--', color='#FF6B6B', linewidth=2,
                label=f'Poly Deg2 (R2={poly_r2:.6f})')
    axes[1].plot(X_smooth, mlp_model.predict(X_smooth), '-', color='#4ECDC4', linewidth=2,
                label=f'MLP (R2={mlp_r2:.6f})')
    axes[1].set_xlabel("M1 Amplitude (mV)")
    axes[1].set_ylabel("M2 Amplitude (mV)")
    axes[1].set_title("Predicting M2 from M1", fontsize=12)
    axes[1].legend(fontsize=9)
    axes[1].grid(alpha=0.15)
    
    # Plot 3: Predict M5 from M2 (hardest pair)
    X_m2 = amp_df['M2'].values.reshape(-1, 1)
    y_m5 = amp_df['M5'].values
    
    poly_model2 = make_pipeline(PolynomialFeatures(2), LinearRegression())
    poly_model2.fit(X_m2, y_m5)
    y_poly2 = poly_model2.predict(X_m2)
    poly_r2_2 = r2_score(y_m5, y_poly2)
    
    mlp_model2 = make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(32,), max_iter=5000, random_state=42))
    mlp_model2.fit(X_m2, y_m5)
    y_mlp2 = mlp_model2.predict(X_m2)
    mlp_r2_2 = r2_score(y_m5, y_mlp2)
    
    X_smooth2 = np.linspace(X_m2.min(), X_m2.max(), 100).reshape(-1, 1)
    
    axes[2].scatter(X_m2, y_m5, color='white', s=80, zorder=5, label='Actual')
    axes[2].plot(X_smooth2, poly_model2.predict(X_smooth2), '--', color='#FF6B6B', linewidth=2,
                label=f'Poly Deg2 (R2={poly_r2_2:.6f})')
    axes[2].plot(X_smooth2, mlp_model2.predict(X_smooth2), '-', color='#4ECDC4', linewidth=2,
                label=f'MLP (R2={mlp_r2_2:.6f})')
    axes[2].set_xlabel("M2 Amplitude (mV)")
    axes[2].set_ylabel("M5 Amplitude (mV)")
    axes[2].set_title("Predicting M5 from M2", fontsize=12)
    axes[2].legend(fontsize=9)
    axes[2].grid(alpha=0.15)
    
    plt.tight_layout()
    plt.savefig(OUT_DIR / "3_cross_mode_correlation.png", dpi=200)
    plt.close()
    
    return corr

# ============================================================
# TEST 4: INVERSE PROBLEM - VOLTAGE ESTIMATION
# ============================================================
def test4_voltage_estimation(sweeps):
    print("\n" + "=" * 60)
    print("TEST 4: INVERSE PROBLEM - VOLTAGE ESTIMATION FROM AMPLITUDE")
    print("=" * 60)
    
    modes = sorted(MODE_COLORS.keys())
    mode_map = {m: i for i, m in enumerate(modes)}
    
    X = np.array([[s['Mean_Amp'], mode_map[s['Mode']]] for s in sweeps])
    y = np.array([s['Voltage'] for s in sweeps])
    
    models = {
        'Polynomial (Deg 2)': make_pipeline(PolynomialFeatures(2), LinearRegression()),
        'Polynomial (Deg 3)': make_pipeline(PolynomialFeatures(3), LinearRegression()),
        'MLP Neural Net': make_pipeline(StandardScaler(),
                            MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=5000, random_state=42)),
    }
    
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    fig.suptitle("Inverse Problem: Estimating Drive Voltage from Amplitude Signal", fontsize=14)
    
    results = []
    
    for idx, (name, model) in enumerate(models.items()):
        # LOO cross-validation
        y_pred = cross_val_predict(model, X, y, cv=LeaveOneOut())
        
        rmse = np.sqrt(mean_squared_error(y, y_pred))
        mae = mean_absolute_error(y, y_pred)
        r2 = r2_score(y, y_pred)
        results.append({'Model': name, 'RMSE (V)': round(rmse, 4), 'MAE (V)': round(mae, 4), 'R2': round(r2, 6)})
        
        print(f"  {name:25s} | RMSE: {rmse:.4f} V | MAE: {mae:.4f} V | R2: {r2:.6f}")
        
        ax = axes[idx]
        for mode in modes:
            mask = np.array([s['Mode'] == mode for s in sweeps])
            ax.scatter(y[mask], y_pred[mask], color=MODE_COLORS[mode], s=80,
                      label=mode, edgecolors='white', linewidths=0.5)
        
        # Perfect prediction line
        ax.plot([0, 11], [0, 11], '--', color='gray', alpha=0.5, linewidth=1)
        ax.set_xlabel("True Voltage (V)", fontsize=11)
        ax.set_ylabel("Predicted Voltage (V)", fontsize=11)
        ax.set_title(f"{name}\nRMSE={rmse:.3f}V, R2={r2:.4f}", fontsize=11)
        ax.set_xlim(0, 11)
        ax.set_ylim(0, 11)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.15)
    
    plt.tight_layout()
    plt.savefig(OUT_DIR / "4_voltage_estimation.png", dpi=200)
    plt.close()
    
    pd.DataFrame(results).to_csv(OUT_DIR / "test4_voltage_estimation_metrics.csv", index=False)
    return results

# ============================================================
# TEST 5: TIME-SERIES FORECASTING (FIRST 30s -> LAST 30s)
# ============================================================
def test5_forecasting(sweeps):
    print("\n" + "=" * 60)
    print("TEST 5: TIME-SERIES FORECASTING (FIRST 30s -> LAST 30s)")
    print("=" * 60)
    
    modes = sorted(MODE_COLORS.keys())
    mode_map = {m: i for i, m in enumerate(modes)}
    
    # Features: statistics from first half of recording
    X = np.array([[s['First_Half_Mean'], s['First_Half_Std'], s['Drift_Slope'],
                   mode_map[s['Mode']], s['Voltage']] for s in sweeps])
    y_mean = np.array([s['Second_Half_Mean'] for s in sweeps])
    y_std = np.array([s['Second_Half_Std'] for s in sweeps])
    
    models = {
        'Polynomial (Deg 2)': make_pipeline(PolynomialFeatures(2), LinearRegression()),
        'MLP Neural Net': make_pipeline(StandardScaler(),
                            MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=5000, random_state=42)),
    }
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    fig.suptitle("Time-Series Forecasting: Predict Second-Half Statistics from First-Half", fontsize=14)
    
    results = []
    
    for m_idx, (name, model) in enumerate(models.items()):
        # Predict second half MEAN
        y_mean_pred = cross_val_predict(model, X, y_mean, cv=LeaveOneOut())
        rmse_mean = np.sqrt(mean_squared_error(y_mean, y_mean_pred))
        r2_mean = r2_score(y_mean, y_mean_pred)
        
        # Predict second half STD
        model2 = make_pipeline(PolynomialFeatures(2), LinearRegression()) if 'Poly' in name else \
                 make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=5000, random_state=42))
        y_std_pred = cross_val_predict(model2, X, y_std, cv=LeaveOneOut())
        rmse_std = np.sqrt(mean_squared_error(y_std, y_std_pred))
        r2_std = r2_score(y_std, y_std_pred)
        
        results.append({
            'Model': name,
            'Mean_RMSE (mV)': round(rmse_mean, 6),
            'Mean_R2': round(r2_mean, 6),
            'Std_RMSE (mV)': round(rmse_std, 6),
            'Std_R2': round(r2_std, 6),
        })
        
        print(f"  {name:25s} | Mean RMSE: {rmse_mean:.6f} mV (R2={r2_mean:.6f}) | Std RMSE: {rmse_std:.6f} mV (R2={r2_std:.6f})")
        
        # Mean prediction plot
        ax = axes[0, m_idx]
        for mode in modes:
            mask = np.array([s['Mode'] == mode for s in sweeps])
            ax.scatter(y_mean[mask], y_mean_pred[mask], color=MODE_COLORS[mode], s=80,
                      label=mode, edgecolors='white', linewidths=0.5)
        ax.plot([0, 150], [0, 150], '--', color='gray', alpha=0.5)
        ax.set_xlabel("True 2nd-Half Mean (mV)")
        ax.set_ylabel("Predicted 2nd-Half Mean (mV)")
        ax.set_title(f"{name} - Mean Forecast\nRMSE={rmse_mean:.4f} mV, R2={r2_mean:.4f}")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.15)
        
        # Std prediction plot
        ax2 = axes[1, m_idx]
        for mode in modes:
            mask = np.array([s['Mode'] == mode for s in sweeps])
            ax2.scatter(y_std[mask], y_std_pred[mask], color=MODE_COLORS[mode], s=80,
                       label=mode, edgecolors='white', linewidths=0.5)
        ax2.set_xlabel("True 2nd-Half Std (mV)")
        ax2.set_ylabel("Predicted 2nd-Half Std (mV)")
        ax2.set_title(f"{name} - Noise Forecast\nRMSE={rmse_std:.6f} mV, R2={r2_std:.4f}")
        ax2.legend(fontsize=7)
        ax2.grid(alpha=0.15)
    
    plt.tight_layout()
    plt.savefig(OUT_DIR / "5_timeseries_forecasting.png", dpi=200)
    plt.close()
    
    pd.DataFrame(results).to_csv(OUT_DIR / "test5_forecasting_metrics.csv", index=False)
    return results

# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    print("=" * 60)
    print("EXPERIMENT 4: ADVANCED ELECTRICAL ANALYSIS (DATASET 3)")
    print("=" * 60)
    
    sweeps = load_raw_data()
    
    # Run all 5 tests
    mode_acc, volt_acc = test1_classification(sweeps)
    test2_spectral(sweeps)
    corr = test3_cross_mode(sweeps)
    volt_results = test4_voltage_estimation(sweeps)
    forecast_results = test5_forecasting(sweeps)
    
    # Save summary
    summary = {
        'Test 1 - Mode Classification Accuracy': f"{mode_acc*100:.1f}%",
        'Test 1 - Voltage Classification Accuracy': f"{volt_acc*100:.1f}%",
        'Test 3 - Min Cross-Mode Correlation': f"{corr.min().min():.4f}",
        'Test 4 - Best Voltage RMSE': f"{min(r['RMSE (V)'] for r in volt_results):.4f} V",
        'Test 5 - Best Mean Forecast RMSE': f"{min(r['Mean_RMSE (mV)'] for r in forecast_results):.6f} mV",
    }
    
    print("\n" + "=" * 60)
    print("EXPERIMENT 4 SUMMARY")
    print("=" * 60)
    for k, v in summary.items():
        print(f"  {k}: {v}")
    
    with open(OUT_DIR / "experiment_4_summary.txt", 'w') as f:
        for k, v in summary.items():
            f.write(f"{k}: {v}\n")
    
    print(f"\nAll outputs saved to: {OUT_DIR}")
    print("=" * 60)
