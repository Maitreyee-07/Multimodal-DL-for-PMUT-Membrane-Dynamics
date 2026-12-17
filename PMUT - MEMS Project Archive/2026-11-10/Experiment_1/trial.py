import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy.signal import find_peaks, savgol_filter
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error, r2_score

# Define data path
DATA_PATH = Path(r"Dataset/Electrical_Dataset/Dataset_1/PMUT_HF2LI_TxRx_Air_10V_100kHz_3MHz_clean.xlsx")

plt.style.use("dark_background")

print(f"Loading data from {DATA_PATH.name}....")

df = pd.read_excel(DATA_PATH, sheet_name='All_Sweeps_Combined')

freq_col = 'frequency'
amp_col = 'amplitude_mV'

print(f"Using '{freq_col}' as Input (X) and '{amp_col}' as Target (Y)")

plt.figure(figsize=(12, 4))
plt.plot(df[freq_col], df[amp_col], color='cyan', alpha=0.6)
plt.title("Full 5000-Point Sweep (Note the vast empty background)")
plt.xlabel("Frequency")
plt.ylabel("Amplitude")
plt.show()