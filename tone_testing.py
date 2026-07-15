

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
import tifffile

# --- Master Configuration Constants ---
T_low = -500.0      # Black point
T_high = 2000      # Threshold boundary (Steepened to pull features out of darkness)
V_cmb = 8000       # 110/255 * 65535 (16-bit connection height anchor)

T_sat = 600     # White point (upper bound)
n = 0.1             # Scaling factor

MAX_VAL = 65535     # 2^16 - 1

# 1. Load your three separate frequency maps (Squeezed to drop hidden dimensions)
map_090 = np.squeeze(np.load("act-planck_dr6.02_coadd_AA_daynight_f090_map_small.npy"))
map_150 = np.squeeze(np.load("act-planck_dr6.02_coadd_AA_daynight_f150_map_small.npy"))
map_220 = np.squeeze(np.load("act-planck_dr6.02_coadd_AA_daynight_f220_map_small.npy"))

# Apply a gentle spatial smoothing filter to suppress high-frequency CMB noise floor fluctuations
sigma_val = 1.2
map_090_smooth = gaussian_filter(map_090.astype(np.float32), sigma=sigma_val)
map_150_smooth = gaussian_filter(map_150.astype(np.float32), sigma=sigma_val)
map_220_smooth = gaussian_filter(map_220.astype(np.float32), sigma=sigma_val)

# --- Core Mathematical Function ---

def tone_curve_linear(x):
    # Linear ramp from T_low to T_sat
    out = (x - T_low) / (T_sat - T_low) * MAX_VAL
    return np.clip(out, 0, MAX_VAL)

# --- Diagnostic Plotting Function ---

def plot_tone_curve():
    print("Generating tone curve diagnostic plot...")
    # Generate an array of input intensities extending 10% past the saturation point
    x_vals = np.linspace(T_low, T_sat * 1.1, 2000)
    y_vals = tone_curve_linear(x_vals)

    plt.figure(figsize=(10, 6))
    
    # Plot the main transfer curve
    plt.plot(x_vals, y_vals, color='blue', lw=2.5, label='16-bit Transfer Curve')

    # Add markers for the critical configuration parameters
    plt.axvline(x=T_high, color='red', linestyle='--', alpha=0.6, label=f'Threshold (T_high = {T_high})')
    plt.axhline(y=V_cmb, color='orange', linestyle='--', alpha=0.6, label=f'CMB Anchor (V_cmb = {V_cmb})')
    plt.axvline(x=T_sat, color='green', linestyle=':', alpha=0.6, label=f'Saturation (T_sat = {T_sat})')

    plt.title('Logarithmic Tone Mapping Profile')
    plt.xlabel('Input Intensity (µK)')
    plt.ylabel('Output 16-bit Value (0 - 65535)')
    plt.xlim([T_low, T_sat * 1.05])
    plt.ylim([0, MAX_VAL * 1.05])
    plt.grid(True, alpha=0.3)
    plt.legend(loc='lower right')
    
    plt.tight_layout()
    plt.show()

processed_090 = np.uint16(np.clip(tone_curve_linear(map_090_smooth), 0, MAX_VAL))
processed_150 = np.uint16(np.clip(tone_curve_linear(map_150_smooth), 0, MAX_VAL))
processed_220 = np.uint16(np.clip(tone_curve_linear(map_220_smooth), 0, MAX_VAL))

color_rgb_array = np.stack([processed_090, processed_150, processed_220], axis=-1)

# Save as 16-bit tif

tifffile.imwrite("small_res_rgb.tif", color_rgb_array)

# 8-bit preview
preview = np.uint8(color_rgb_array // 256)
final_image = Image.fromarray(preview)
final_image.show()