"""
straight_rgb.py
---------------
Direct RGB rendering pipeline for ACT multifrequency CMB maps.

Maps the three frequency bands directly to RGB color channels:
  R = f090 (90 GHz)
  G = f150 (150 GHz)
  B = f220 (220 GHz)

Each band is independently processed through a piecewise tone curve consisting
of a smooth hyperbolic linear ramp up to T_high, followed by a logarithmic
compression section up to T_sat. The hyperbolic smoothing (delta parameter)
rounds off the sharp kink at zero to prevent pixel errors in negative-signal regions.

Output is rendered as 8-bit RGB for display and saved as a TIFF.

Key parameters:
  T_low  -- black point (input value that maps to 0)
  T_high -- threshold where linear section hands off to log compression
  V_cmb  -- output brightness at the T_high boundary (16-bit scale)
  T_sat  -- white point (input value that maps to MAX_VAL)
  n      -- log compression scaling factor
"""

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter

# --- Master Configuration Constants ---
T_low = -500.0      # Black point
T_high = 200      # Threshold boundary (Steepened to pull features out of darkness)
V_cmb = 28000       # 110/255 * 65535 (16-bit connection height anchor)

T_sat = 40000     # White point (upper bound)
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

def tone_curve_log(x):
    """
    Piecewise tone curve mapping raw telescope intensity (µK) to 16-bit output values.

    Uses a smooth hyperbolic function (sqrt(x^2 + delta^2) - delta) instead of abs(x)
    to round off the sharp discontinuity at zero, preventing pixel errors
    in low-signal CMB regions. Below x_at_thresh the curve is a linear ramp from 0 to
    V_cmb. Above x_at_thresh it switches to logarithmic compression up to MAX_VAL,
    slowly bringing out the detail in bright galactic structures.

    Args:
        x: Input intensity array in µK (any shape, float32 recommended)

    Returns:
        Float array clipped to [0, MAX_VAL]. Caller converts to uint8/uint16.
    """

    # Smooth hyperbolic alternative (Rounds off the sharp point around 0)
    delta = 50.0  
    x_smooth = np.sqrt(x**2 + delta**2) - delta
    x_smooth = np.clip(x_smooth, 0, T_sat)

    V_floor = 0

    # Dynamically calculate the exact threshold intersection point for x_smooth
    x_at_thresh = np.sqrt(T_high**2 + delta**2) - delta
    
    # Smooth linear ramp out of 0 up to V_cmb anchor; 
    f_low = V_floor + ((V_cmb - V_floor) / x_at_thresh) * x_smooth

    # Logarithmic curve for intensities extending beyond the threshold
    denominator = np.log10(n * (T_sat - T_high) + 1)
    log_argument = np.maximum(n * (x_smooth - x_at_thresh) + 1, 1.0)
    numerator = np.log10(log_argument)
    f_high = ((MAX_VAL - V_cmb) / denominator) * numerator + V_cmb

    # Piecewise split based on the smooth threshold boundary
    out = np.where(x_smooth < x_at_thresh, f_low, f_high)
    
    # Clip to MAX_VAL to stop values from ever wrapping around past 65535
    return np.clip(out, 0, MAX_VAL)


# --- Diagnostic Plotting Function ---
def plot_tone_curve():
    """
    Plot showing the shape of the active tone curve over the full
    input range from T_low to T_sat. Marks T_high, V_cmb, and T_sat as
    reference lines so the effect of each parameter is immediately visible.
    Does not save to disk unless uncommented.
    """

    print("Generating tone curve diagnostic plot...")
    # Generate an array of input intensities extending 10% past the saturation point
    x_vals = np.linspace(T_low, T_sat * 1.1, 2000)
    y_vals = tone_curve_log(x_vals)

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

# 2. Process each smoothed channel array through the log curve
# Calculated in full 16-bit precision, then bit-shifted down to 8-bit for the PIL array
processed_090 = np.uint8(np.clip(tone_curve_log(map_090_smooth) / MAX_VAL * 255, 0, 255))
processed_150 = np.uint8(np.clip(tone_curve_log(map_150_smooth) / MAX_VAL * 255, 0, 255))
processed_220 = np.uint8(np.clip(tone_curve_log(map_220_smooth) / MAX_VAL * 255, 0, 255))

# 3. Stack the three processed 8-bit channels along a new axis to make a true RGB image
color_rgb_array = np.stack([processed_090, processed_150, processed_220], axis=-1)
print("Processing complete.")

plot_tone_curve()

# 5. Convert the stacked matrix to an image, display, and cache
final_image = Image.fromarray(color_rgb_array)
final_image.show()
final_image.save("small_res_rgb.tif")