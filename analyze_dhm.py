import os
import struct
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def read_dhm_bin(filepath):
    """
    Reads a DHM phase .bin file.
    The file contains a 23-byte header followed by 32-bit float phase data.
    Bytes 6-9: Width (uint32)
    Bytes 10-13: Height (uint32)
    """
    with open(filepath, 'rb') as f:
        header = f.read(23)
        # Unpack width and height (little-endian unsigned int)
        w, h = struct.unpack('<II', header[6:14])
        
        # Read the rest of the file as float32
        data = np.fromfile(f, dtype=np.float32)
        
        # Reshape to 2D array
        data = data.reshape((h, w))
        
    return data, w, h

def main():
    # Example file from the dataset
    bin_file = Path(r'Dataset\DHM\M1_841_52kHZ\M1_10V\Bin\00001_phase.bin')
    
    if not bin_file.exists():
        print(f"File not found: {bin_file}")
        return
        
    print(f"Analyzing {bin_file.name}...")
    phase_data, width, height = read_dhm_bin(bin_file)
    
    print(f"Image Dimensions: {width} x {height}")
    print(f"Phase Min: {phase_data.min():.4f} rad")
    print(f"Phase Max: {phase_data.max():.4f} rad")
    print(f"Phase Mean: {phase_data.mean():.4f} rad")
    
    # Plotting
    plt.figure(figsize=(8, 6))
    # Display the phase data. Since it's wrapped between -pi and pi, a cyclic colormap like 'hsv' or 'twilight' is ideal.
    im = plt.imshow(phase_data, cmap='twilight', extent=[0, width, 0, height])
    plt.colorbar(im, label='Phase (radians)')
    plt.title(f"DHM Phase Map: {bin_file.name}")
    plt.xlabel("X (pixels)")
    plt.ylabel("Y (pixels)")
    
    # Save the plot
    output_path = r'C:\Users\jaygo\Desktop\DESKTOP\PMUT - MEMS Project\Output\dhm_phase_plot.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\nPlot saved to {output_path}")
    
    # Optionally, you can also show the plot if running interactively
    # plt.show()

if __name__ == '__main__':
    main()
