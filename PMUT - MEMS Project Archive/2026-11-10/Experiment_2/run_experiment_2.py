import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Machine Learning
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import KBinsDiscretizer, StandardScaler
import umap

# PyTorch for AutoEncoder
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# Set Paths
ROOT_DIR = Path(r"c:\Users\jaygo\Desktop\DESKTOP\PMUT - MEMS Project")
DATA_DIR = ROOT_DIR / "Dataset" / "Electrical_Dataset" / "Dataset_2_Processed"
EXP_DIR = ROOT_DIR / "Experiment_2"
OUT_DIR = EXP_DIR / "Dataset2_Results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.style.use('dark_background')

# ---------------------------------------------------------
# 1. DATA LOADING
# ---------------------------------------------------------
def load_data():
    print("Loading Dataset 2 files...")
    all_data = []
    for file in DATA_DIR.glob("*.xlsx"):
        print(f" Reading {file.name}...")
        # Sheet 1 contains the actual data
        df = pd.read_excel(file, sheet_name=1)
        
        # Standardize columns
        freq_col = [c for c in df.columns if 'freq' in c.lower()][0]
        amp_col = [c for c in df.columns if 'amp' in c.lower() or c.lower() == 'r'][0]
        phase_col = [c for c in df.columns if 'phase' in c.lower() and 'std' not in c.lower() and 'pwr' not in c.lower()][0]
        
        # Optional: extract voltage from acquisition name if available, else assign a dummy
        if 'acquisition_name' in df.columns:
            df['Voltage'] = df['acquisition_name'].str.extract(r'(\d+)V').astype(float)
            df['Voltage'].fillna(10.0, inplace=True)
        else:
            df['Voltage'] = 10.0
            
        temp = df[[freq_col, amp_col, phase_col, 'Voltage']].copy()
        temp.columns = ['Frequency', 'Amplitude', 'Phase', 'Voltage']
        
        # Identify mode based on frequency range
        mean_freq = temp['Frequency'].mean()
        if mean_freq < 600000: mode = 'M1'
        elif mean_freq < 1200000: mode = 'M2'
        elif mean_freq < 1600000: mode = 'M3'
        elif mean_freq < 2000000: mode = 'M4'
        else: mode = 'M5'
        
        temp['Mode'] = mode
        all_data.append(temp)
        
    final_df = pd.concat(all_data, ignore_index=True)
    # Convert Amp to mV if it's in V
    if final_df['Amplitude'].max() < 0.1:
        final_df['Amplitude'] *= 1000.0
    # Convert Frequency to kHz if it's in Hz
    if final_df['Frequency'].max() > 100000:
        final_df['Frequency'] /= 1000.0
        
    print(f"Total rows loaded: {len(final_df)}")
    return final_df

# ---------------------------------------------------------
# 2. EXPLORATORY DATA ANALYSIS
# ---------------------------------------------------------
def perform_eda(df):
    print("Generating EDA Plots...")
    
    # Freq vs Amplitude
    plt.figure(figsize=(10, 5))
    sns.scatterplot(data=df, x='Frequency', y='Amplitude', hue='Mode', s=10, alpha=0.5, edgecolor=None)
    plt.title("Frequency vs Amplitude (Dataset 2)")
    plt.savefig(OUT_DIR / "eda_freq_vs_amp.png", dpi=150)
    plt.close()
    
    # Freq vs Phase
    plt.figure(figsize=(10, 5))
    sns.scatterplot(data=df, x='Frequency', y='Phase', hue='Mode', s=10, alpha=0.5, edgecolor=None)
    plt.title("Frequency vs Phase (Dataset 2)")
    plt.savefig(OUT_DIR / "eda_freq_vs_phase.png", dpi=150)
    plt.close()

# ---------------------------------------------------------
# 3. MODEL BENCHMARKING
# ---------------------------------------------------------
def benchmark_models(df):
    print("Benchmarking Models (Freq -> Amp)...")
    X = df[['Frequency']].values
    y = df['Amplitude'].values
    
    # For speed and evaluation, sample if too large
    if len(X) > 50000:
        idx = np.random.choice(len(X), 50000, replace=False)
        X, y = X[idx], y[idx]
        
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    models = {
        "Linear Regression": LinearRegression(),
        "Polynomial (Deg 3)": None, # Handled specially
        "Decision Tree": DecisionTreeRegressor(max_depth=10, random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=50, max_depth=10, random_state=42, n_jobs=-1)
    }
    
    results = []
    
    for name, model in models.items():
        if name == "Polynomial (Deg 3)":
            poly = PolynomialFeatures(degree=3)
            X_poly_train = poly.fit_transform(X_train)
            X_poly_test = poly.transform(X_test)
            m = LinearRegression()
            m.fit(X_poly_train, y_train)
            y_pred = m.predict(X_poly_test)
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        results.append({"Model": name, "RMSE": rmse, "R2": r2})
        print(f"  {name}: RMSE={rmse:.4f}, R2={r2:.4f}")
        
    pd.DataFrame(results).to_csv(OUT_DIR / "model_benchmarks.csv", index=False)

# ---------------------------------------------------------
# 4. EMBEDDINGS & UMAP
# ---------------------------------------------------------
class LitAutoEncoder(nn.Module):
    def __init__(self, input_dim, latent_dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, latent_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, input_dim)
        )
        
    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z)

def generate_embeddings(df):
    print("Generating Embeddings & UMAP...")
    # Subsample for UMAP to keep it reasonable for a dashboard (~10,000 points)
    n_samples = min(10000, len(df))
    df_sample = df.sample(n_samples, random_state=42).reset_index(drop=True)
    
    features = df_sample[['Frequency', 'Amplitude', 'Phase', 'Voltage']].values
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)
    
    # ----------------
    # Sparse Embedding
    # ----------------
    print("  Creating Sparse Embeddings (KBinsDiscretizer)...")
    est = KBinsDiscretizer(n_bins=15, encode='onehot-dense', strategy='quantile')
    sparse_emb = est.fit_transform(features_scaled)
    
    # ----------------
    # Dense Embedding (AutoEncoder)
    # ----------------
    print("  Creating Dense Embeddings (PyTorch AutoEncoder)...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = LitAutoEncoder(input_dim=4, latent_dim=16).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()
    
    X_tensor = torch.FloatTensor(features_scaled).to(device)
    dataset = TensorDataset(X_tensor, X_tensor)
    loader = DataLoader(dataset, batch_size=256, shuffle=True)
    
    # Train quickly
    model.train()
    for epoch in range(15):
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            out = model(batch_x)
            loss = criterion(out, batch_y)
            loss.backward()
            optimizer.step()
            
    # Extract dense latent space
    model.eval()
    with torch.no_grad():
        dense_emb = model.encoder(X_tensor).cpu().numpy()
        
    # ----------------
    # UMAP Projection
    # ----------------
    print("  Running UMAP on Sparse Embeddings...")
    reducer_sparse = umap.UMAP(n_neighbors=15, min_dist=0.1, n_components=2, random_state=42)
    umap_sparse = reducer_sparse.fit_transform(sparse_emb)
    
    print("  Running UMAP on Dense Embeddings...")
    reducer_dense = umap.UMAP(n_neighbors=15, min_dist=0.1, n_components=2, random_state=42)
    umap_dense = reducer_dense.fit_transform(dense_emb)
    
    # Save combined results
    df_sample['UMAP_Sparse_X'] = umap_sparse[:, 0]
    df_sample['UMAP_Sparse_Y'] = umap_sparse[:, 1]
    df_sample['UMAP_Dense_X'] = umap_dense[:, 0]
    df_sample['UMAP_Dense_Y'] = umap_dense[:, 1]
    
    df_sample.to_csv(OUT_DIR / "umap_embeddings.csv", index=False)
    print(f"Embeddings saved to {OUT_DIR / 'umap_embeddings.csv'}")

if __name__ == "__main__":
    df = load_data()
    perform_eda(df)
    benchmark_models(df)
    generate_embeddings(df)
    print("Experiment 2 Pipeline Completed Successfully!")
