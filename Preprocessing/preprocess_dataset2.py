import os
import pandas as pd
import numpy as np
import re
from pathlib import Path

def process_chunk(chunk_df, chunk_num, voltage_val, acq_name):
    # chunk_df is filtered to a specific chunk
    # fieldname is in the 'fieldname' column
    # transpose it
    fields = chunk_df['fieldname'].values
    
    # Filter out all null columns
    chunk_df_cleaned = chunk_df.dropna(how='all', axis=1)
    
    # Extract only data columns that have actual values
    data_cols = [c for c in chunk_df_cleaned.columns if c not in ['chunk', 'timestamp', 'size', 'fieldname']]
    
    # Create a new dataframe where columns are fields
    records = []
    
    for _, row in chunk_df_cleaned.iterrows():
        field = row['fieldname']
        vals = row[data_cols].values
        records.append(pd.Series(vals, name=field))
    
    if not records:
        return pd.DataFrame()
        
    df_transposed = pd.concat(records, axis=1)
    
    # Add metadata columns
    df_transposed.insert(0, 'chunk', chunk_num)
    df_transposed.insert(1, 'voltage_V', voltage_val)
    df_transposed.insert(2, 'acquisition_name', acq_name)
    
    # Add calculated columns if they exist
    if 'frequency' in df_transposed.columns:
        df_transposed.insert(3, 'frequency_kHz', df_transposed['frequency'] / 1000.0)
    if 'r' in df_transposed.columns:
        df_transposed.insert(4, 'amplitude_mV', df_transposed['r'] * 1000.0)
    if 'phase' in df_transposed.columns:
        df_transposed.insert(5, 'phase_deg', df_transposed['phase'] * 180.0 / np.pi)
        
    return df_transposed


def main():
    base_dir = Path('Dataset/Electrical_Dataset/Dataset_2')
    out_dir = Path('Dataset/Electrical_Dataset/Dataset_2_Processed')
    out_dir.mkdir(parents=True, exist_ok=True)
    
    freq_folders = [f for f in base_dir.iterdir() if f.is_dir() and ' TO ' in f.name]
    
    for freq_folder in freq_folders:
        print(f'Processing frequency range: {freq_folder.name}...')
        volt_folders = [f for f in freq_folder.iterdir() if f.is_dir()]
        
        all_data = []
        
        for v_folder in volt_folders:
            # Extract voltage from folder name e.g. DM_1800K_1940k_10V_000 -> 10
            match = re.search(r'_(\d+)V_', v_folder.name)
            if match:
                voltage_val = int(match.group(1))
            else:
                voltage_val = None
                
            csv_path = v_folder / 'dev1265_demods_0_sample_00000.csv'
            header_path = v_folder / 'dev1265_demods_0_sample_header_00000.csv'
            
            if not csv_path.exists():
                print(f'  Missing csv in {v_folder.name}')
                continue
                
            try:
                print(f'  Reading {v_folder.name}...')
                df = pd.read_csv(csv_path, sep=';', low_memory=False)
                
                # Check for 'chunk' column
                if 'chunk' not in df.columns:
                    print(f'  No chunk column in {csv_path}')
                    continue
                    
                chunks = df['chunk'].unique()
                for c in chunks:
                    chunk_df = df[df['chunk'] == c]
                    processed_chunk = process_chunk(chunk_df, c, voltage_val, v_folder.name)
                    if not processed_chunk.empty:
                        all_data.append(processed_chunk)
                        
            except Exception as e:
                print(f'  Error processing {csv_path}: {e}')
                
        if all_data:
            combined_df = pd.concat(all_data, ignore_index=True)
            combined_df.insert(0, 'point_index', range(1, len(combined_df) + 1))
            
            # Sort by voltage then chunk
            combined_df = combined_df.sort_values(['voltage_V', 'chunk'])
            
            out_file = out_dir / f'{freq_folder.name}_Combined.xlsx'
            print(f'  -> Saving combined file to {out_file}...')
            
            with pd.ExcelWriter(out_file, engine='openpyxl') as writer:
                # 1. Save metadata summary
                summary_data = {
                    'Field': ['Context', 'Source files'],
                    'Value': [
                        f'Combined data for frequency range {freq_folder.name}',
                        '10 folders (various voltages) combined'
                    ]
                }
                pd.DataFrame(summary_data).to_excel(writer, sheet_name='Summary', index=False, header=False)
                
                # 2. Save all sweeps
                combined_df.to_excel(writer, sheet_name='All_Sweeps_Combined', index=False)
                
                # 3. Save Sweep sheets based on chunk numbers across all voltages
                unique_chunks = combined_df['chunk'].unique()
                for i, c in enumerate(unique_chunks):
                    sweep_df = combined_df[combined_df['chunk'] == c]
                    sweep_df.to_excel(writer, sheet_name=f'Sweep_{i+1}', index=False)
                
                # 4. Save downsampled plot data
                if len(combined_df) > 1000:
                    combined_df.iloc[::10, :].to_excel(writer, sheet_name='Plot_Data_Downsampled', index=False)
                    
            print(f'  Successfully created {out_file}\n')

if __name__ == '__main__':
    main()
