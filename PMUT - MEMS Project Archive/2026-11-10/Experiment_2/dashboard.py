import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path
from PIL import Image

# Setup Paths
ROOT_DIR = Path(r"c:\Users\jaygo\Desktop\DESKTOP\PMUT - MEMS Project")
OUT_DIR = ROOT_DIR / "Experiment_2" / "Dataset2_Results"

st.set_page_config(page_title="PMUT Experiment 2", layout="wide")

st.title("🎛️ PMUT Experiment 2 Dashboard")
st.markdown("Analyzing Electrical Dataset 2: Multi-Model Benchmarks & Embeddings Space")

# --- EDA Section ---
st.header("1. Exploratory Data Analysis")
col1, col2 = st.columns(2)
try:
    with col1:
        st.image(Image.open(OUT_DIR / "eda_freq_vs_amp.png"), caption="Frequency vs Amplitude")
    with col2:
        st.image(Image.open(OUT_DIR / "eda_freq_vs_phase.png"), caption="Frequency vs Phase")
except Exception as e:
    st.warning("EDA images not found. Run `run_experiment_2.py` first.")

# --- Models Section ---
st.header("2. Regression Model Benchmarks")
st.markdown("Predicting **Amplitude** from **Frequency** across Dataset 2.")
try:
    df_models = pd.read_csv(OUT_DIR / "model_benchmarks.csv")
    st.dataframe(df_models.style.highlight_max(subset=['R2'], color='lightgreen').highlight_min(subset=['RMSE'], color='lightgreen'), use_container_width=True)
except:
    st.warning("Model benchmarks not found.")

# --- Embeddings Section ---
st.header("3. Learned Embeddings Space (UMAP)")
st.markdown("Visualizing Dense (PyTorch AutoEncoder) vs Sparse (Discretized TF-IDF) latent spaces.")

try:
    df_umap = pd.read_csv(OUT_DIR / "umap_embeddings.csv")
    
    # Add more coloring options
    color_by = st.radio("Color clusters by:", options=["Mode", "Voltage", "Frequency", "Amplitude", "Phase"], horizontal=True)
    
    col3, col4 = st.columns(2)
    
    # Determine if the selected color feature is continuous or categorical
    is_continuous = color_by in ["Frequency", "Amplitude", "Phase"]
    
    with col3:
        st.subheader("Dense Embeddings (AutoEncoder)")
        fig_dense = px.scatter(df_umap, x="UMAP_Dense_X", y="UMAP_Dense_Y", color=color_by, 
                               hover_data=["Frequency", "Amplitude", "Phase", "Mode", "Voltage"], 
                               color_continuous_scale="Viridis" if is_continuous else None,
                               color_discrete_sequence=None if is_continuous else px.colors.qualitative.Pastel)
        fig_dense.update_layout(template="plotly_dark")
        st.plotly_chart(fig_dense, use_container_width=True)

    with col4:
        st.subheader("Sparse Embeddings (Discretized)")
        fig_sparse = px.scatter(df_umap, x="UMAP_Sparse_X", y="UMAP_Sparse_Y", color=color_by, 
                                hover_data=["Frequency", "Amplitude", "Phase", "Mode", "Voltage"],
                                color_continuous_scale="Viridis" if is_continuous else None,
                                color_discrete_sequence=None if is_continuous else px.colors.qualitative.Pastel)
        fig_sparse.update_layout(template="plotly_dark")
        st.plotly_chart(fig_sparse, use_container_width=True)
        
except Exception as e:
    st.warning(f"UMAP embeddings not found or error loading: {e}")
