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

import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from pathlib import Path
from scipy import stats
from scipy.fft import fft, fftfreq
from scipy.signal import periodogram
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
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "Dataset" / "Electrical_Dataset" / "Dataset_3_Processed"
OUT_DIR = ROOT_DIR / "Paper3_Results" / "experiment_4"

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
def forecast_statistics(time_values, amp_values):
    """Use only observed samples for features and only future samples for targets."""
    midpoint = time_values[0] + 30.0
    half = np.searchsorted(time_values, midpoint)
    if half < 2 or len(time_values) - half < 2:
        raise ValueError("A forecast requires at least two samples before and after the 30 s cutoff")
    first, second = amp_values[:half], amp_values[half:]
    return {
        'First_Half_Mean': np.mean(first),
        'First_Half_Std': np.std(first),
        'First_Half_Drift_Slope': stats.linregress(time_values[:half], first).slope,
        'Second_Half_Mean': np.mean(second),
        'Second_Half_Std': np.std(second),
        'Forecast_Cutoff_s': midpoint,
        'Last_Observed_s': time_values[half - 1],
        'First_Target_s': time_values[half],
    }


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
            group = group.sort_values(time_col)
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
            dominant_magnitude = yf[dominant_freq_idx]
            
            sweeps.append({
                'Mode': mode, 'Voltage': int(voltage),
                'Mean_Amp': mean_amp, 'Std_Amp': std_amp,
                'Min_Amp': min_amp, 'Max_Amp': max_amp,
                'SNR': snr, 'Kurtosis': kurt, 'Skewness': skewness,
                'Drift_Slope': slope, 'Drift_R2': r_val**2,
                'Dominant_Freq_Hz': dominant_freq, 'Dominant_FFT_Magnitude': dominant_magnitude,
                **forecast_statistics(time_values, amp_values),
                'Raw_Amplitude': amp_values, 'Raw_Time': time_values,
            })
    
    expected = {(mode, voltage) for mode in MODE_COLORS for voltage in range(1, 11)}
    if len(sweeps) != len(expected) or {(s['Mode'], s['Voltage']) for s in sweeps} != expected:
        raise ValueError(f"Expected 50 unique mode/voltage recordings in {DATA_DIR}; loaded {len(sweeps)}")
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
                    'Drift_Slope', 'Drift_R2', 'Dominant_Freq_Hz', 'Dominant_FFT_Magnitude']
    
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
    pd.DataFrame(X, columns=feature_cols).assign(
        Mode=y_mode, Voltage=y_voltage, Predicted_Mode=y_mode_pred, Predicted_Voltage=y_volt_pred
    ).to_csv(OUT_DIR / "test1_classification_predictions.csv", index=False)
    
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
    
    methods = (('Mean removed', 'constant', 'boxcar'),
               ('Linear detrend', 'linear', 'boxcar'),
               ('Linear detrend + Hann', 'linear', 'hann'))
    fig, axes = plt.subplots(len(methods), 5, figsize=(24, 10), layout='constrained')
    fig.suptitle("Low-frequency envelope power spectral density (color = voltage)", fontsize=14)
    
    voltage_cmap = plt.cm.plasma
    voltage_norm = plt.Normalize(1, 10)
    diagnostics = []
    
    for m_idx, mode in enumerate(sorted(MODE_COLORS.keys())):
        mode_sweeps = [s for s in sweeps if s['Mode'] == mode]
        
        for s in mode_sweeps:
            amp = s['Raw_Amplitude']
            time = s['Raw_Time']
            steps = np.diff(time)
            dt = np.mean(steps)
            color = voltage_cmap(voltage_norm(s['Voltage']))
            for row, (name, detrend, window) in enumerate(methods):
                freq, psd = periodogram(amp, fs=1 / dt, detrend=detrend, window=window)
                peak = int(np.argmax(psd[1:])) + 1
                axes[row, m_idx].plot(freq[1:200], psd[1:200], alpha=0.7, color=color)
                diagnostics.append({
                    'Mode': mode, 'Voltage': s['Voltage'], 'Processing': name,
                    'Sample_Count': len(amp), 'Sampling_Rate_Hz': 1 / dt,
                    'Bin_Width_Hz': freq[1], 'Max_Sample_Interval_Deviation_s': np.max(np.abs(steps - dt)),
                    'Peak_Bin': peak, 'Peak_Frequency_Hz': freq[peak], 'Peak_PSD_mV2_per_Hz': psd[peak],
                })
        
        axes[0, m_idx].set_title(f"{mode} ({MODE_FREQS[mode]})", color=MODE_COLORS[mode], fontsize=11)
        axes[-1, m_idx].set_xlabel("Frequency (Hz)")
        for row, (name, _, _) in enumerate(methods):
            if m_idx == 0:
                axes[row, m_idx].set_ylabel(f"{name}\nPSD (mV²/Hz)")
            axes[row, m_idx].grid(alpha=0.1)
    
    # Add colorbar for voltage
    sm = plt.cm.ScalarMappable(cmap=voltage_cmap, norm=voltage_norm)
    sm.set_array([])
    fig.colorbar(sm, ax=axes, label="Drive Voltage (V)", shrink=0.6)
    
    plt.savefig(OUT_DIR / "2_fft_spectral_analysis.png", dpi=200)
    plt.close()
    pd.DataFrame(diagnostics).to_csv(OUT_DIR / "test2_spectral_sensitivity.csv", index=False)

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
    drive_voltage = np.asarray(voltages).reshape(-1, 1)
    residuals = amp_df - LinearRegression().fit(drive_voltage, amp_df).predict(drive_voltage)
    residual_corr = residuals.corr()
    corr.to_csv(OUT_DIR / "test3_raw_mode_correlation.csv")
    residual_corr.to_csv(OUT_DIR / "test3_voltage_adjusted_mode_correlation.csv")
    print("\n  Pearson Correlation Matrix (Mode Amplitudes):")
    print(corr.to_string())
    
    fig, axes = plt.subplots(1, 4, figsize=(25, 5))
    
    # Plot 1: Correlation heatmap
    sns.heatmap(corr, annot=True, fmt='.4f', cmap='coolwarm', vmin=0.99, vmax=1.0,
                ax=axes[0], linewidths=0.5)
    axes[0].set_title("Raw correlation across voltages", fontsize=12)
    sns.heatmap(residual_corr, annot=True, fmt='.3f', cmap='coolwarm', vmin=-1, vmax=1,
                ax=axes[3], linewidths=0.5)
    axes[3].set_title("Correlation after linear voltage adjustment", fontsize=12)
    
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
    axes[1].set_title("M2 vs M1 (in-sample fits)", fontsize=12)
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
    axes[2].set_title("M5 vs M2 (in-sample fits)", fontsize=12)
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
    print("TEST 4: VOLTAGE ESTIMATION FROM AMPLITUDE AND KNOWN MODE")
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
    fig.suptitle("Estimating Drive Voltage from Mean Amplitude and Known Mode", fontsize=14)
    
    results = []
    conditions = pd.DataFrame({
        'Mode': [s['Mode'] for s in sweeps],
        'Mean_Amplitude_mV': X[:, 0],
        'Measured_Voltage_V': y,
    })
    predictions = []
    
    for idx, (name, model) in enumerate(models.items()):
        # LOO cross-validation
        y_pred = cross_val_predict(model, X, y, cv=LeaveOneOut())
        
        rmse = np.sqrt(mean_squared_error(y, y_pred))
        mae = mean_absolute_error(y, y_pred)
        r2 = r2_score(y, y_pred)
        results.append({'Model': name, 'RMSE (V)': round(rmse, 4), 'MAE (V)': round(mae, 4), 'R2': round(r2, 6)})
        predictions.append(conditions.assign(Model=name, Predicted_Voltage_V=y_pred))
        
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
    pd.concat(predictions, ignore_index=True).to_csv(
        OUT_DIR / "test4_voltage_estimation_predictions.csv", index=False
    )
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
    feature_cols = ['First_Half_Mean', 'First_Half_Std', 'First_Half_Drift_Slope']
    X = np.array([[*(s[key] for key in feature_cols), mode_map[s['Mode']], s['Voltage']] for s in sweeps])
    y_mean = np.array([s['Second_Half_Mean'] for s in sweeps])
    y_std = np.array([s['Second_Half_Std'] for s in sweeps])
    
    models = {
        'Persistence': None,
        'Polynomial (Deg 2)': make_pipeline(PolynomialFeatures(2), LinearRegression()),
        'MLP Neural Net': make_pipeline(StandardScaler(),
                            MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=5000, random_state=42)),
    }
    
    fig, axes = plt.subplots(2, len(models), figsize=(18, 12))
    fig.suptitle("Time-Series Forecasting: Predict Second-Half Statistics from First-Half", fontsize=14)
    
    results = []
    predictions = []
    observed_columns = ['Mode', 'Voltage', *feature_cols,
                        'Forecast_Cutoff_s', 'Last_Observed_s', 'First_Target_s',
                        'Second_Half_Mean', 'Second_Half_Std']
    observed = pd.DataFrame(sweeps, columns=observed_columns)
    
    for m_idx, (name, model) in enumerate(models.items()):
        if model is None:
            y_mean_pred, y_std_pred = X[:, 0], X[:, 1]
        else:
            y_mean_pred = cross_val_predict(model, X, y_mean, cv=LeaveOneOut())
            y_std_pred = cross_val_predict(model, X, y_std, cv=LeaveOneOut())
        rmse_mean = np.sqrt(mean_squared_error(y_mean, y_mean_pred))
        r2_mean = r2_score(y_mean, y_mean_pred)
        rmse_std = np.sqrt(mean_squared_error(y_std, y_std_pred))
        r2_std = r2_score(y_std, y_std_pred)
        predictions.append(observed.assign(Model=name, Predicted_Mean_mV=y_mean_pred, Predicted_Std_mV=y_std_pred))
        
        results.append({
            'Model': name,
            'Mean_RMSE (mV)': round(rmse_mean, 6),
            'Mean_R2': r2_mean,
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
    pd.concat(predictions, ignore_index=True).to_csv(OUT_DIR / "test5_forecasting_predictions.csv", index=False)
    return results

# ============================================================
# MAIN
# ============================================================
def main():
    global DATA_DIR, OUT_DIR
    parser = argparse.ArgumentParser(description="Experiment 4 electrical diagnostics")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    DATA_DIR, OUT_DIR = args.data_dir, args.output_dir

    print("=" * 60)
    print("EXPERIMENT 4: ADVANCED ELECTRICAL ANALYSIS (DATASET 3)")
    print("=" * 60)
    
    try:
        sweeps = load_raw_data()
    except ValueError as error:
        parser.error(str(error))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    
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


if __name__ == "__main__":
    main()
