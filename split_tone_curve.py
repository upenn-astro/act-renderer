"""
split_tone_curve.py
-------------------
Memory-mapped HD HSV rendering pipeline for full-resolution ACT CMB maps.

An extended version of tone_curve.py designed to handle very large maps that
exceed available RAM. Uses numpy memory-mapped files as disk-backed scratch
arrays so each channel (H, S, V) is computed and flushed to disk independently
before final assembly, avoiding the need to hold the full image in memory.

Pipeline stages:
  A. Hue    -- computed from smoothed f220-f090 difference via base_hue_calculation_from_diff()
  B. Sat    -- computed from smoothed f090 via sigmoid tone_curve_s()
  C. Value  -- computed from f150 in row chunks via log tone_curve_log() with
               a piecewise brightness boost profile that lifts low-signal CMB regions
  D. Assembly -- HSV chunks converted to RGB row-by-row and written to disk
  E. Point source detection -- local contrast excess in the raw RGB map flags
               compact bright sources, which are highlighted in hot pink

Output: 16-bit RGB TIFF + lightweight 8-bit preview window.
Temporary scratch files are automatically deleted after export.

Diagnostic functions: scatter_3D_colored(), histogram_analysis(), plot_transfer_curves()
"""

import os
import gc
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
import tifffile
from matplotlib.colors import rgb_to_hsv, hsv_to_rgb
from mpl_toolkits.mplot3d import Axes3D

# --- Master Configuration Constants ---
T_low = -500     # Black point
T_high = 150      # Threshold boundary (Steepened to pull features out of darkness)
V_cmb = 15000     # 110/255 * 65535

T_sat = 15000     # White point(upper bound)
n = 0.1

MAX_VAL = 65535  # 2^16 - 1


# Quadrature Weights for [f090, f150, f220]
# Adjust these constants to change how strongly each frequency band contributes to brightness
QUAD_A, QUAD_B, QUAD_C = 0.5, 1.0, 6
NORM_FACTOR = np.sqrt(QUAD_A + QUAD_B + QUAD_C)


"""map_090 = np.load("act_dr4dr6_coadd_AA_daynight_f090_map_small.npy", mmap_mode='r')  
map_150 = np.load("act_dr4dr6_coadd_AA_daynight_f150_map_small.npy", mmap_mode='r')
map_220 = np.load("act-planck_dr6.02_coadd_AA_daynight_f220_map_small.npy", mmap_mode='r')
"""
map_090 = np.load("act-planck_dr6.02_coadd_AA_daynight_f090_map_small.npy", mmap_mode='r')  
map_150 = np.load("act-planck_dr6.02_coadd_AA_daynight_f150_map_small.npy", mmap_mode='r')
map_220 = np.load("act-planck_dr6.02_coadd_AA_daynight_f220_map_small.npy", mmap_mode='r')
# --- Core Mathematical Functions ---

def tone_curve_log(x):
    """
    Piecewise log tone curve for brightness. Identical to tone_curve.py
    but returns uint16 for the 16-bit HD pipeline.
    See tone_curve.py for full parameter documentation.
    """

    # Smooth hyperbolic alternative
    delta = 50.0  # Smoothing scale in µK (rounds off the sharp point around 0)
    x_smooth = np.sqrt(x**2 + delta**2) - delta
    x_smooth = np.clip(x_smooth, 0, T_sat)

    V_floor = 0

    # Because x_smooth changes the value at T_high slightly, 
    # we dynamically calculate the exact threshold intersection point
    x_at_thresh = np.sqrt(T_high**2 + delta**2) - delta
    
    # Smooth linear ramp out of 0
    f_low = V_floor + ((V_cmb - V_floor) / x_at_thresh) * x_smooth

    # Logarithmic curve for intensities beyond the threshold
    denominator = np.log10(n * (T_sat - T_high) + 1)
    log_argument = np.maximum(n * (x_smooth - x_at_thresh) + 1, 1.0)
    numerator = np.log10(log_argument)
    f_high = ((MAX_VAL - V_cmb) / denominator) * numerator + V_cmb

    # Piecewise split based on the smooth threshold boundary
    out = np.where(x_smooth < x_at_thresh, f_low, f_high)
    
    # Clip to MAX_VAL to stop values from wrapping around past 65535
    
    return np.uint16(np.clip(out, 0, MAX_VAL))


def tone_curve_s(x, midpoint=200, steepness=0.005):
    """
    Sigmoid tone curve for saturation. Identical to tone_curve.py
    but used within the memory-mapped HD pipeline.
    See tone_curve.py for full parameter documentation.
    """
    # Apply the hyperbolic smoothing here to prevent saturation kinking
    delta = 50.0  
    x_smooth = np.sqrt(x**2 + delta**2) - delta
    
    out = MAX_VAL / (1 + np.exp(-steepness * (x_smooth - midpoint)))
    return np.uint16(np.clip(out, 0, MAX_VAL))


def base_hue_calculation_from_diff(diff):
    """
    Converts a smoothed spectral difference map to a 16-bit hue channel.
    Identical logic to tone_curve.py but called on pre-smoothed data in
    the HD pipeline to avoid re-smoothing inside the function.
    See tone_curve.py for full parameter documentation.
    """

    mean_diff = np.mean(diff)
    hue_low  = mean_diff - 150
    hue_high =  1000  # Stretched to give the core a wider gradient range

    diff_clipped = np.clip(diff, hue_low, hue_high)
    norm = (diff_clipped - hue_low) / (hue_high - hue_low)

    orange = np.array([0.949, 0.396, 0.133])
    blue   = np.array([0.0, 0.467, 0.733])

    R_grad = np.zeros_like(norm)
    G_grad = np.zeros_like(norm)
    B_grad = np.zeros_like(norm)

    # Use a symmetric non-overlapping split at 0.5 to avoid double application
    # of both left and right transforms in the same region which produced
    # a bias toward the orange end.
    left_section  = norm < 0.5
    right_section = norm >= 0.5

    # --- LEFT SECTION: Blue to White ---
    # Bending the path creates an ice-blue/teal continuous hue transition
    t_left = norm / 0.5
    R_grad[left_section] = blue[0] + (1 - blue[0]) * (t_left[left_section] ** 1.5)
    G_grad[left_section] = blue[1] + (1 - blue[1]) * t_left[left_section]
    B_grad[left_section] = blue[2] + (1 - blue[2]) * (t_left[left_section] ** 0.8)

    # --- RIGHT SECTION: White to Orange ---
    # Bending the path here creates a rich yellow-to-fiery-orange continuous hue spectrum
    t_right = (norm - 0.5) / 0.5
    R_grad[right_section] = 1.0 - (1 - orange[0]) * t_right[right_section]
    G_grad[right_section] = 1.0 - (1 - orange[1]) * (t_right[right_section])
    B_grad[right_section] = 1.0 - (1 - orange[2]) * (t_right[right_section])

    rgb_stack = np.stack([R_grad, G_grad, B_grad], axis=-1)
    return np.uint16(rgb_to_hsv(rgb_stack)[..., 0] * MAX_VAL)

# --- HD Memory-Mapped Processing Pipeline ---

def hsv_processing_hd():
    """
    Memory-mapped HD rendering pipeline for full-resolution maps too large
    to fit in RAM. Computes H, S, and V channels sequentially, flushing each
    to a disk-backed numpy memmap before moving to the next, then assembles
    the final RGB image in 2000-row chunks.

    Step A — Hue:
        Computes smoothed f220-f090 difference, passes through
        base_hue_calculation_from_diff(), writes to temp_H.npy.

    Step B — Saturation:
        Passes smoothed f090 through tone_curve_s(), writes to temp_S.npy.

    Step C — Value:
        Passes f150 row chunks through tone_curve_log() with a piecewise
        brightness boost profile. Writes to temp_V.npy.

    Step D — Assembly:
        Reads H/S/V chunks, converts HSV->RGB via hsv_to_rgb(), detects
        point sources by local brightness excess in the raw RGB map, colors
        them hot pink, and writes final RGB to res_rgb_out.npy.

    Output: Saves small_res.tif as 16-bit RGB TIFF. Generates 8-bit preview.
    Deletes all temp_*.npy scratch files on completion.
    """

    height, width = map_150.shape
    print(f"-> Map Dimensions Verified: {height} x {width} pixels.")

    # 2. Allocate scratch space directly on your solid-state drive
    print("-> Creating virtual file matrices on disk...")
    H_mmap = np.lib.format.open_memmap('temp_H.npy', mode='w+', dtype=np.uint16, shape=(height, width))
    S_mmap = np.lib.format.open_memmap('temp_S.npy', mode='w+', dtype=np.uint16, shape=(height, width))
    V_mmap = np.lib.format.open_memmap('temp_V.npy', mode='w+', dtype=np.uint16, shape=(height, width))

    # Pre-generate smoothed background matrices globally to feed the processing loops
    print("-> Pre-smoothing maps for background extraction...")
    map_090_smooth = gaussian_filter(map_090.astype(np.float32), sigma=1.1)
    map_150_smooth = gaussian_filter(map_150.astype(np.float32), sigma=1.1)
    map_220_smooth = gaussian_filter(map_220.astype(np.float32), sigma=1.1)

    # Compute and Isolate Hue ---
    print("-> Calculating Hue (f220 - f090) and flushing to storage...")
    diff_smooth = map_220_smooth - map_090_smooth
    
    H_mmap[:, :] = base_hue_calculation_from_diff(diff_smooth)
    H_mmap.flush() 
    del diff_smooth
    gc.collect()

    # --- Step B: Compute and Isolate Saturation ---
    print("-> Calculating Saturation (f090) and flushing to storage...")
    S_mmap[:, :] = tone_curve_s(map_090_smooth, midpoint=200, steepness=0.005)
    S_mmap.flush()
    gc.collect()

    # --- Step C: Compute and Isolate Value/Lightness (f150-based value channel) ---
    print("-> Calculating Value via row-by-row f150 tone curve...")
    
    v_chunk_rows = 2000
    xp = [-500,  200,  500,  15000]
    fp = [ 1.9,  1.9,  1.0,    1.0]

    for i in range(0, height, v_chunk_rows):
        end = min(i + v_chunk_rows, height)
        
        r150 = map_150[i:end, :].astype(np.float32)
        v_raw_chunk = tone_curve_log(r150).astype(np.float32)
        boost_profile = np.interp(r150, xp, fp)
        v_boosted = np.clip(v_raw_chunk * boost_profile, 0, MAX_VAL)
        V_mmap[i:end, :] = np.uint16(v_boosted)

        del r150, v_raw_chunk, boost_profile, v_boosted
        gc.collect()

    V_mmap.flush()
    gc.collect()

    # Chunk-Based Assembly and Color Conversion ---
    print("-> Virtual files ready. Beginning row-by-row HSV to RGB conversion...")
    final_rgb_mmap = np.lib.format.open_memmap('res_rgb_out.npy', mode='w+', dtype=np.uint16, shape=(height, width, 3))
    
    chunk_rows = 2000  
    for i in range(0, height, chunk_rows): 
        end = min(i + chunk_rows, height)
        print(f"-> Merging row segment: {i} to {end}...")

        h_chunk = H_mmap[i:end, :].astype(np.float32) / MAX_VAL
        s_chunk = S_mmap[i:end, :].astype(np.float32) / MAX_VAL
        v_chunk = V_mmap[i:end, :].astype(np.float32) / MAX_VAL

        hsv_chunk = np.stack([h_chunk, s_chunk, v_chunk], axis=-1)
        rgb_chunk = hsv_to_rgb(hsv_chunk)

        # APPLICATION PATCH: Process each smoothed channel array through 8-bit dynamic scaling metrics
        processed_090 = np.uint8(np.clip(tone_curve_log(map_090_smooth[i:end, :]) / MAX_VAL * 255, 0, 255))
        processed_150 = np.uint8(np.clip(tone_curve_log(map_150_smooth[i:end, :]) / MAX_VAL * 255, 0, 255))
        processed_220 = np.uint8(np.clip(tone_curve_log(map_220_smooth[i:end, :]) / MAX_VAL * 255, 0, 255))

        # Re-normalize variables back into 0.0-1.0 float ranges to drive local contrast calculation
        r_raw = processed_090.astype(np.float32) / 255.0
        g_raw = processed_150.astype(np.float32) / 255.0
        b_raw = processed_220.astype(np.float32) / 255.0

        rgb_lum = (r_raw + g_raw + b_raw) / 3.0
        rgb_lum_blur = gaussian_filter(rgb_lum, sigma=3.0)
        excess = rgb_lum - rgb_lum_blur
        ps_mask = excess > 0.28

        hsv_ps = rgb_to_hsv(rgb_chunk)
        hsv_ps[ps_mask, 0] = 0.9   # hot pink hue
        hsv_ps[ps_mask, 1] = 1.0   # full saturation
        hsv_ps[ps_mask, 2] = np.clip(hsv_ps[ps_mask, 2] * 2.0,  0, 1.0)  # boost brightness
        rgb_chunk = hsv_to_rgb(hsv_ps)

        # Write directly to the output file matrix
        final_rgb_mmap[i:end, :, :] = np.uint16(np.clip(rgb_chunk * MAX_VAL, 0, MAX_VAL))
        
        del h_chunk, s_chunk, v_chunk, hsv_chunk, rgb_chunk, r_raw, g_raw, b_raw, rgb_lum, rgb_lum_blur, excess, ps_mask, processed_090, processed_150, processed_220
        gc.collect()

    final_rgb_mmap.flush()
    print("-> Master array generated on disk. Initializing file compression...")

    # 3. Export to final master TIFF file
    tifffile.imwrite("small_res.tif", final_rgb_mmap)
    print("Saved small_res.tif successfully!")

    # 4. Generate lightweight preview window
    preview_pixels = final_rgb_mmap[::, ::, :]
    preview_float = preview_pixels.astype(np.float32) / MAX_VAL
    preview = Image.fromarray(np.uint8(preview_float * 255))
    
    # Clean up file references before launching window
    del final_rgb_mmap, H_mmap, S_mmap, V_mmap, map_090_smooth, map_150_smooth, map_220_smooth
    gc.collect()
    
    # Remove temporary disk cache files to keep your workspace clean
    for temp_file in ['temp_H.npy', 'temp_S.npy', 'temp_V.npy', 'res_rgb_out.npy']:
        if os.path.exists(temp_file):
            os.remove(temp_file)

    preview.show()


def scatter_3D_colored(num_points=10000):
    """
    3D phase space scatter plot of f090/f150/f220 colored by final HSV-derived
    RGB values. Uses quadrature luminosity for V in this diagnostic context.
    See tone_curve.py scatter_3D_colored() for full documentation.

    Args:
        num_points: Number of randomly sampled pixels to plot
    """

    from matplotlib.colors import hsv_to_rgb
    plt.close('all')

    diff_smooth = gaussian_filter((map_220 - map_090).astype(np.float32), sigma=1.4)
    H_channel = base_hue_calculation_from_diff(diff_smooth)

    s_smooth = gaussian_filter(map_090.astype(np.float32), sigma=1.4)
    S_channel = tone_curve_s(s_smooth, midpoint=200, steepness=0.005)

    lum = np.sqrt(QUAD_A * (map_090.astype(np.float32)**2) + QUAD_B * (map_150.astype(np.float32)**2) + QUAD_C * (map_220.astype(np.float32)**2)) / NORM_FACTOR
    v_raw = tone_curve_log(lum).astype(np.float32)
    xp = [-500,  200,  500,  15000]
    fp = [ 1.9,  1.9,  1.0,    1.0]
    boost_profile = np.interp(lum, xp, fp)
    V_channel = np.uint16(np.clip(v_raw * boost_profile, 0, MAX_VAL))
    del lum, v_raw, boost_profile

    H_norm = H_channel.astype(np.float32) / MAX_VAL
    S_norm = S_channel.astype(np.float32) / MAX_VAL
    V_norm = V_channel.astype(np.float32) / MAX_VAL

    hsv_float = np.stack([H_norm, S_norm, V_norm], axis=-1)
    rgb_float = hsv_to_rgb(hsv_float)

    f090_flat = map_090.flatten()
    f150_flat = map_150.flatten()
    f220_flat = map_220.flatten()
    rgb_flat = rgb_float.reshape(-1, 3) 

    np.random.seed(42) 
    indices = np.random.choice(len(f090_flat), size=num_points, replace=False)

    x = f090_flat[indices]
    y = f150_flat[indices]
    z = f220_flat[indices]
    colors_sampled = rgb_flat[indices]

    fig = plt.figure(figsize=(11, 8))
    ax = fig.add_subplot(111, projection='3d')

    ax.scatter(x, y, z, c=colors_sampled, s=3, alpha=0.8, edgecolors='none')

    ax.set_xlabel('f090 (µK)')
    ax.set_ylabel('f150 (µK)')
    ax.set_zlabel('f220 (µK)')
    ax.set_title(f'3D Color-Mapped Phase Space (Random Sample of {num_points} Pixels)')

    ax.set_xlim([-500, 3000])
    ax.set_ylim([-500, 3000])
    ax.set_zlim([-500, 5000])
    ax.view_init(elev=20, azim=40)

    plt.tight_layout()
    plt.show()


def histogram_analysis():
    """
    Log-scale histograms of H, S, V channels in 16-bit units.
    Uses quadrature luminosity for V in this diagnostic context.
    See tone_curve.py histogram_analysis() for full documentation.
    """

    plt.close('all')

    diff_smooth = gaussian_filter((map_220 - map_090).astype(np.float32), sigma=1.4)
    H_channel = base_hue_calculation_from_diff(diff_smooth)

    s_smooth = gaussian_filter(map_090.astype(np.float32), sigma=1.4)
    S_channel = tone_curve_s(s_smooth, midpoint=200, steepness=0.005)

    lum = np.sqrt(QUAD_A * (map_090.astype(np.float32)**2) + QUAD_B * (map_150.astype(np.float32)**2) + QUAD_C * (map_220.astype(np.float32)**2)) / NORM_FACTOR
    v_raw = tone_curve_log(lum).astype(np.float32)
    
    blue_mask = (H_channel > 25700) & (H_channel < 46340)
    v_boosted = v_raw.copy()
    v_boosted[blue_mask] = np.clip(v_raw[blue_mask] * 1.9, 0, MAX_VAL)
    V_channel = np.uint16(v_boosted)
    xp = [-500,  200,  500,  15000]
    fp = [ 1.9,  1.9,  1.0,    1.0]
    boost_profile = np.interp(lum, xp, fp)
    
    v_boosted = np.clip(v_raw * boost_profile, 0, MAX_VAL)
    V_channel = np.uint16(v_boosted)
    del lum, v_raw, boost_profile
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].hist(H_channel.flatten(), bins=65536, range=(0, MAX_VAL), color='purple', alpha=0.7)
    axes[0].set_title('Hue Distribution')
    axes[0].set_xlabel('Hue (0-65535)')
    axes[0].set_ylabel('Pixel Count')
    axes[0].set_yscale('log')  

    axes[1].hist(S_channel.flatten(), bins=65536, range=(0, MAX_VAL), color='gray', alpha=0.7)
    axes[1].set_title('Saturation Distribution')
    axes[1].set_xlabel('Saturation (0-65535)')
    axes[1].set_yscale('log')

    axes[2].hist(V_channel.flatten(), bins=65536, range=(0, MAX_VAL), color='orange', alpha=0.7)
    axes[2].set_title('Value (Brightness) Distribution')
    axes[2].set_xlabel('Value (0-65535)')
    axes[2].set_yscale('log')

    plt.tight_layout()
    plt.show()


def plot_transfer_curves():
    """
    2x3 diagnostic grid of channel maps and transfer curves.
    See tone_curve.py plot_transfer_curves() for full documentation.
    """
    
    plt.close('all')

    x_hue = np.linspace(-500, 1000, 1000)      
    x_sat = np.linspace(-500, 2000, 1000)      
    x_val = np.linspace(-2000, 15000, 2000)    

    h_vals = base_hue_calculation_from_diff(x_hue)
    s_vals = tone_curve_s(x_sat, midpoint=200, steepness=0.005)
    v_vals = tone_curve_log(x_val)

    diff_smooth = gaussian_filter((map_220 - map_090).astype(np.float32), sigma=1.1)
    H_channel_map = base_hue_calculation_from_diff(diff_smooth)
    
    s_smooth = gaussian_filter(map_090.astype(np.float32), sigma=1.1)
    S_channel_map = tone_curve_s(s_smooth, midpoint=200, steepness=0.005)
    
    V_channel_map = tone_curve_log(map_150)

    fig, axes = plt.subplots(2, 3, figsize=(15, 8), gridspec_kw={'height_ratios': [1, 1]})

    im0 = axes[0, 0].imshow(H_channel_map, cmap='twilight')
    axes[0, 0].set_title('Calculated Hue Map')
    axes[0, 0].axis('off')
    fig.colorbar(im0, ax=axes[0, 0], fraction=0.046, pad=0.04)

    im1 = axes[0, 1].imshow(S_channel_map, cmap='gray')
    axes[0, 1].set_title('Calculated Saturation Map')
    axes[0, 1].axis('off')
    fig.colorbar(im1, ax=axes[0, 1], fraction=0.046, pad=0.04)

    im2 = axes[0, 2].imshow(V_channel_map, cmap='inferno')
    axes[0, 2].set_title('Calculated Value (Brightness) Map')
    axes[0, 2].axis('off')
    fig.colorbar(im2, ax=axes[0, 2], fraction=0.046, pad=0.04)

    axes[1, 0].plot(x_hue, h_vals, color='purple', lw=2.5)
    axes[1, 0].set_title('Hue Mapping Profile')
    axes[1, 0].set_xlabel('Physical Difference (f220 - f090)')
    axes[1, 0].set_ylabel('Output Hue (0-65535)')
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].plot(x_sat, s_vals, color='magenta', lw=2.5)
    axes[1, 1].set_title('Saturation S-Curve')
    axes[1, 1].set_xlabel('Input Intensity (f090)')
    axes[1, 1].set_ylabel('Output Saturation (0-65535)')
    axes[1, 1].grid(True, alpha=0.3)

    axes[1, 2].plot(x_val, v_vals, color='orange', lw=2.5)
    axes[1, 2].set_title('Symmetric Value/Lightness Curve')
    axes[1, 2].set_xlabel('Input Intensity (f150)')
    axes[1, 2].set_ylabel('Output Value (0-65535)')
    axes[1, 2].grid(True, alpha=0.3)
    axes[1, 2].legend()

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    hsv_processing_hd()