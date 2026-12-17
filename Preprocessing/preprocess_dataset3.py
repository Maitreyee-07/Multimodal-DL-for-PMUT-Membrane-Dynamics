import os
import pandas as pd
import re
from pathlib import Path

def main():
    base_dir = Path('Electrical_Dataset/Dataset_3')
    out_dir = Path('Electrical_Dataset/Dataset_3_Processed')
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Process only directories containing 'Resonant Freq'
    freq_folders = [f for f in base_dir.iterdir() if f.is_dir() and 'Resonant Freq' in f.name]
    
    for freq_folder in freq_folders:
        print(f'Processing frequency range: {freq_folder.name}...')
        
        # Get all .txt files inside the folder
        txt_files = list(freq_folder.glob('*.txt'))
        
        all_data = []
        
        for txt_file in txt_files:
            # Extract voltage from filename e.g. DM_Plotter_482kHz_10V.txt -> 10
            match = re.search(r'_(\d+)V\.txt', txt_file.name)
            if match:
                voltage_val = int(match.group(1))
            else:
                voltage_val = None
                
            try:
                print(f'  Reading {txt_file.name}...')
                
                # The file has 5 lines of comments/headers starting with %
                # Line 5 is `% Time (s), Amplitude (V)`
                # We skip the first 5 rows and read the semicolon-delimited data.
                df = pd.read_csv(
                    txt_file, 
                    sep=';', 
                    skiprows=5, 
                    header=None,
                    names=['Time_s', 'Amplitude_V']
                )
                
                df.insert(0, 'voltage_V', voltage_val)
                df.insert(1, 'source_file', txt_file.name)
                
                all_data.append(df)
                        
            except Exception as e:
                print(f'  Error processing {txt_file.name}: {e}')
                
        if all_data:
            combined_df = pd.concat(all_data, ignore_index=True)
            
            # Sort by voltage then Time_s
            combined_df = combined_df.sort_values(['voltage_V', 'Time_s'])
            combined_df.insert(0, 'point_index', range(1, len(combined_df) + 1))
            
            # Use safe name for output (e.g. replace any forbidden chars if necessary, though it should be fine)
            out_file = out_dir / f'{freq_folder.name}_Combined.xlsx'
            print(f'  -> Saving combined file to {out_file}...')
            
            with pd.ExcelWriter(out_file, engine='openpyxl') as writer:
                # 1. Save metadata summary
                summary_data = {
                    'Field': ['Context', 'Source files'],
                    'Value': [
                        f'Combined plotter data for {freq_folder.name}',
                        '10 .txt files (various voltages) combined'
                    ]
                }
                pd.DataFrame(summary_data).to_excel(writer, sheet_name='Summary', index=False, header=False)
                
                # 2. Save all data combined
                combined_df.to_excel(writer, sheet_name='All_Data_Combined', index=False)
                
                # 3. Save Voltage sheets separately
                unique_voltages = sorted([v for v in combined_df['voltage_V'].unique() if pd.notnull(v)])
                for v in unique_voltages:
                    volt_df = combined_df[combined_df['voltage_V'] == v]
                    volt_df.to_excel(writer, sheet_name=f'{v}V_Data', index=False)
                
                # 4. Save downsampled plot data
                if len(combined_df) > 1000:
                    combined_df.iloc[::10, :].to_excel(writer, sheet_name='Plot_Data_Downsampled', index=False)
                    
            print(f'  Successfully created {out_file}\n')

if __name__ == '__main__':
    main()
