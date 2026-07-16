"""
tone_curve.py
-------------
HSV-based false-color rendering pipeline for ACT multifrequency CMB maps.

Encodes three frequency bands into a single image using the HSV color model:
  H (Hue)        = spectral index derived from the f220-f090 difference,
                   mapped through a blue->orange gradient and converted to
                   a hue angle via RGB->HSV extraction
  S (Saturation) = f090 signal strength passed through a sigmoid tone curve,
                   so stronger emission regions appear more vivid
  V (Value)      = f150 brightness passed through a piecewise log tone curve,
                   with a low-intensity boost profile applied to lift CMB detail

The pipeline converts HSV->RGB in float space and saves as a 16-bit TIFF.
Diagnostic functions are included for histogram analysis, 3D phase space
scatter plots, and transfer curve visualization.

Key parameters:
  T_low, T_high, T_sat -- tone curve black/threshold/white points (µK)
  V_cmb                -- 16-bit output anchor at the T_high boundary
  n                    -- log compression scaling factor
"""

from matplotlib.colors import rgb_to_hsv
from matplotlib.pylab import norm
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
import tifffile
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.colors import hsv_to_rgb

map_090 = np.squeeze(np.load("act_dr4dr6_coadd_AA_daynight_f090_map_small.npy"))  # Remove any singleton dimensions to get a 2D array
map_150 = np.squeeze(np.load("act_dr4dr6_coadd_AA_daynight_f150_map_small.npy"))
map_220 = np.squeeze(np.load("act-planck_dr6.02_coadd_AA_daynight_f220_map_small.npy"))

T_low = -500     # Black point
T_high = 150.0      # Threshold boundary
V_cmb = 28271       # 110/255 * 65535

T_sat = 15000.0     # White point(upper bound)
n = 0.05

MAX_VAL = 65535  # 2^16 - 1

def tone_curve_log(x):
    """
    Piecewise log tone curve for brightness (Value channel).
    Maps raw f150 intensity (µK) to 16-bit output using a smooth hyperbolic
    linear ramp below T_high and log compression above it.
    Returns uint16 array clipped to [0, MAX_VAL].
    """

    delta = 500.0  # Smoothing scale in µK (rounds off the sharp point around 0)
    x_smooth = np.sqrt(x**2 + delta**2) - delta
    x_smooth = np.clip(x_smooth, 0, T_sat)

    V_floor = 0  # Strictly honoring Josh's zero baseline rule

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
    return np.uint16(out)


def tone_curve_s(x, midpoint=200, steepness=0.005):
    """
    Sigmoid tone curve for saturation.
    Takes the absolute value of the input (via hyperbolic smoothing) and
    maps it through a sigmoid so weak-signal CMB pixels get low saturation
    and strong-signal pixels get high saturation.
    Returns uint16 array clipped to [0, MAX_VAL].

    Args:
        x:          Input intensity array in µK
        midpoint:   Input value (µK) at which saturation reaches 50% of MAX_VAL
        steepness:  Controls how sharply saturation rises around the midpoint
    """
    # Apply the hyperbolic smoothing here to prevent saturation kinking
    delta = 100.0  
    x_smooth = np.sqrt(x**2 + delta**2) - delta
    
    out = MAX_VAL / (1 + np.exp(-steepness * (x_smooth - midpoint)))
    return np.uint16(np.clip(out, 0, MAX_VAL))


def plot_tone_curve():
    """
    Diagnostic plot overlaying both tone_curve_log and tone_curve_s on the
    same axes, with vertical markers at zero, T_high, and T_sat.
    Saves output to tone_curve_plot.png and displays interactively.
    """

    plt.close('all')
    x_val = np.linspace(-1000, 15000, 10000)
    y_log = tone_curve_log(x_val.astype(np.float32)).astype(np.float64)
    y_sig = tone_curve_s(x_val.astype(np.float32), midpoint=200, steepness=0.005).astype(np.float64)

    plt.figure(figsize=(10, 6))
    plt.plot(x_val, y_log, label='tone_curve_log', color='blue', linewidth=2)
    plt.plot(x_val, y_sig, label='tone_curve_s', color='orange', linewidth=2)
    plt.axvline(0, color='gray', linestyle='--', linewidth=1, label='Zero')
    plt.axvline(150, color='red', linestyle='--', linewidth=1, label='T_high')
    plt.axvline(15000, color='green', linestyle='--', linewidth=1, label='T_sat')
    plt.title('Tone Curve Transfer Functions')
    plt.xlabel('Input Intensity (µK)')
    plt.ylabel('Output 16-bit Value')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('tone_curve_plot.png', dpi=150)
    plt.show()


def base_hue_calculation_from_diff(diff):
    """
    Converts a difference map (f220 - f090) into a 16-bit hue channel.

    Centers the input range on the mean difference so the gradient is balanced
    around the typical CMB background. Maps the normalized difference through
    a two-section RGB gradient (blue->white on the left, white->orange on the
    right), then extracts only the H component via RGB->HSV conversion.
    This ensures hue varies with spectral index while S and V remain
    controlled by the telescope data.

    Args:
        diff: 2D float array of per-pixel (f220 - f090) differences in µK

    Returns:
        uint16 array of hue values in [0, MAX_VAL]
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


def hsv_processing():
    """
    Main rendering function. Assembles H, S, V channels from the data,
    converts to RGB in float space, saves as 16-bit TIFF, and shows an 8-bit
    preview window.

    Channel assignments:
      H = base_hue_calculation_from_diff(smoothed f220 - f090)
      S = tone_curve_s(smoothed f090)
      V = tone_curve_log(f150) with a piecewise brightness boost profile
          that applies 1.9x lift to low-signal CMB regions (< 200 µK)
    """

    diff_smooth = gaussian_filter((map_220 - map_090).astype(np.float32), sigma=1.1)
    H_channel = base_hue_calculation_from_diff(diff_smooth)

    s_smooth = gaussian_filter(map_090.astype(np.float32), sigma=1.1)
    S_channel = tone_curve_s(s_smooth, midpoint=200, steepness=0.005)

    # Calculate Value (Brightness)
    v_raw = tone_curve_log(map_150).astype(np.float32)

    # Pure CMB (< 200 µK) gets the full 1.9x boost
    # Lower-density gas (200 µK to 500 µK) smoothly tapers from 1.9x down to 1.0x
    # Galactic Core (> 500 µK) stays untouched at 1.0x
    xp = [-500,  200,  500,  15000]
    fp = [ 1.9,  1.9,  1.0,    1.0]
    boost_profile = np.interp(map_150, xp, fp)
    
    # Apply the stable physical boost profile
    v_boosted = np.clip(v_raw * boost_profile, 0, MAX_VAL)
    V_channel = np.uint16(v_boosted)

    # 4. Assemble clean 16-bit image array and save as .tif
    # PIL does not support 16-bit HSV so we convert HSV->RGB manually via float
    H_norm = H_channel.astype(np.float32) / MAX_VAL
    S_norm = S_channel.astype(np.float32) / MAX_VAL
    V_norm = V_channel.astype(np.float32) / MAX_VAL

    # Convert HSV to RGB in float space
    hsv_float = np.stack([H_norm, S_norm, V_norm], axis=-1)
    rgb_float = hsv_to_rgb(hsv_float)

    # Scale to 16-bit and save as .tif
    rgb_16bit = np.uint16(np.clip(rgb_float * MAX_VAL, 0, MAX_VAL))
    tifffile.imwrite("small_res.tif", rgb_16bit)
    print("Saved small_res.tif")

    # Show a downscaled 8-bit preview
    preview = Image.fromarray(np.uint8(rgb_float * 255))
    preview.show()

hsv_processing()


def scatter_3D_colored(num_points=10000):
    """
    Diagnostic 3D scatter plot of the three frequency bands in physical units,
    with each point colored by its final rendered RGB value from the HSV pipeline.
    Randomly subsamples the full map to num_points to reduce lag.
    Axis limits are clamped to [-500, 3000] µK to exclude extreme point source outliers.

    Args:
        num_points: Number of pixels to randomly sample for the scatter plot
    """

    from matplotlib.colors import hsv_to_rgb
    plt.close('all')

    # 1. Compute full spatial channels so Gaussian filters function correctly
    diff_smooth = gaussian_filter((map_220 - map_090).astype(np.float32), sigma=1.1)
    H_channel = base_hue_calculation_from_diff(diff_smooth)

    s_smooth = gaussian_filter(map_090.astype(np.float32), sigma=1.1)
    S_channel = tone_curve_s(s_smooth, midpoint=200, steepness=0.005)

    v_raw = tone_curve_log(map_150).astype(np.float32)
    xp = [-500,  200,  500,  15000]
    fp = [ 1.9,  1.9,  1.0,    1.0]
    boost_profile = np.interp(map_150, xp, fp)
    V_channel = np.uint16(np.clip(v_raw * boost_profile, 0, MAX_VAL))

    # 2. Build full-resolution RGB float array [0.0, 1.0]
    H_norm = H_channel.astype(np.float32) / MAX_VAL
    S_norm = S_channel.astype(np.float32) / MAX_VAL
    V_norm = V_channel.astype(np.float32) / MAX_VAL

    hsv_float = np.stack([H_norm, S_norm, V_norm], axis=-1)
    rgb_float = hsv_to_rgb(hsv_float)

    # 3. Flatten coordinates and colors identically
    f090_flat = map_090.flatten()
    f150_flat = map_150.flatten()
    f220_flat = map_220.flatten()
    rgb_flat = rgb_float.reshape(-1, 3) 

    # 4. Strictly sample a safe number of points to eliminate machine lag
    np.random.seed(42) # Seeded for reproducible distributions
    indices = np.random.choice(len(f090_flat), size=num_points, replace=False)

    x = f090_flat[indices]
    y = f150_flat[indices]
    z = f220_flat[indices]
    colors_sampled = rgb_flat[indices]

    # 5. Plotting the 3D phase space
    fig = plt.figure(figsize=(11, 8))
    ax = fig.add_subplot(111, projection='3d')

    # Pass the matching image-space colors straight into the 'c' parameter
    ax.scatter(x, y, z, c=colors_sampled, s=3, alpha=0.8, edgecolors='none')

    ax.set_xlabel('f090 (µK)')
    ax.set_ylabel('f150 (µK)')
    ax.set_zlabel('f220 (µK)')
    ax.set_title(f'3D Color-Mapped Phase Space (Random Sample of {num_points} Pixels)')

    # Focus axis limits on the core data clusters to ignore wild point-source outliers
    ax.set_xlim([-500, 3000])
    ax.set_ylim([-500, 3000])
    ax.set_zlim([-500, 5000])

    # Angle the view to clearly separate the clusters
    ax.view_init(elev=20, azim=40)

    plt.tight_layout()
    plt.show()

# Run the 3D analysis
#scatter_3D_colored()


def histogram_analysis():
    """
    Function plotting log-scale histograms of the H, S, and V
    channels across the full map in 16-bit units.
    """
    plt.close('all')

    # 1. Replicate exact 16-bit channel processing from your new script
    # Smooth and calculate Hue
    diff_smooth = gaussian_filter((map_220 - map_090).astype(np.float32), sigma=1.1)
    H_channel = base_hue_calculation_from_diff(diff_smooth)

    # Smooth and calculate Saturation
    s_smooth = gaussian_filter(map_090.astype(np.float32), sigma=1.1)
    S_channel = tone_curve_s(s_smooth, midpoint=200, steepness=0.005)

    # Calculate and boost Value (Brightness)
    v_raw = tone_curve_log(map_150).astype(np.float32)
    blue_mask = (H_channel > 25700) & (H_channel < 46340)
    v_boosted = v_raw.copy()
    v_boosted[blue_mask] = np.clip(v_raw[blue_mask] * 1.9, 0, MAX_VAL)
    V_channel = np.uint16(v_boosted)
    xp = [-500,  200,  500,  15000]
    fp = [ 1.9,  1.9,  1.0,    1.0]
    boost_profile = np.interp(map_150, xp, fp)
    
    # Apply the stable physical boost profile
    v_boosted = np.clip(v_raw * boost_profile, 0, MAX_VAL)
    V_channel = np.uint16(v_boosted)
    # 2. Setup Figure and Plot Histograms (Adapted for 16-bit range)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # Hue Distribution
    axes[0].hist(H_channel.flatten(), bins=65536, range=(0, MAX_VAL), color='purple', alpha=0.7)
    axes[0].set_title('Hue Distribution')
    axes[0].set_xlabel('Hue (0-65535)')
    axes[0].set_ylabel('Pixel Count')
    axes[0].set_yscale('log')  # Kept log-scale for tracking sparse high-intensity features

    # Saturation Distribution
    axes[1].hist(S_channel.flatten(), bins=65536, range=(0, MAX_VAL), color='gray', alpha=0.7)
    axes[1].set_title('Saturation Distribution')
    axes[1].set_xlabel('Saturation (0-65535)')
    axes[1].set_yscale('log')

    # Value (Brightness) Distribution
    axes[2].hist(V_channel.flatten(), bins=65536, range=(0, MAX_VAL), color='orange', alpha=0.7)
    axes[2].set_title('Value (Brightness) Distribution')
    axes[2].set_xlabel('Value (0-65535)')
    axes[2].set_yscale('log')

    plt.tight_layout()
    plt.show()


def plot_transfer_curves():
    """
    Diagnostic 2x3 grid showing the mathematical transfer curves alongside
    grayscale maps of each computed channel.

    Top row:    Grayscale images of H, S, and V channel maps with colorbars
    Bottom row: 1D transfer curve plots for hue (vs f220-f090 difference),
                saturation (vs f090 intensity), and value (vs f150 intensity)
    """
    plt.close('all')

    # 1. Generate clean range profiles for the X-axes
    # We span negative to positive to visibly show the new symmetric behavior
    x_hue = np.linspace(-500, 1000, 1000)      # Difference spectrum range
    x_sat = np.linspace(-500, 2000, 1000)      # f090 input range
    x_val = np.linspace(-2000, 15000, 2000)    # f150 input range

    # 2. Compute 1D mathematical graph lines using your active 16-bit functions
    h_vals = base_hue_calculation_from_diff(x_hue)
    s_vals = tone_curve_s(x_sat, midpoint=200, steepness=0.005)
    v_vals = tone_curve_log(x_val)

    # 3. Compute the full 2D spatial channel maps for the top row display
    diff_smooth = gaussian_filter((map_220 - map_090).astype(np.float32), sigma=1.1)
    H_channel_map = base_hue_calculation_from_diff(diff_smooth)
    
    s_smooth = gaussian_filter(map_090.astype(np.float32), sigma=1.1)
    S_channel_map = tone_curve_s(s_smooth, midpoint=200, steepness=0.005)
    
    V_channel_map = tone_curve_log(map_150)

    # 4. Setup 2x3 Grid (Top row: Image maps, Bottom row: Mathematical curves)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), gridspec_kw={'height_ratios': [1, 1]})

    # --- TOP ROW: Grayscale channel images ---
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

    # --- BOTTOM ROW: Mathematical Curves ---
    # Hue Curve
    axes[1, 0].plot(x_hue, h_vals, color='purple', lw=2.5)
    axes[1, 0].set_title('Hue Mapping Profile')
    axes[1, 0].set_xlabel('Physical Difference (f220 - f090)')
    axes[1, 0].set_ylabel('Output Hue (0-65535)')
    axes[1, 0].grid(True, alpha=0.3)

    # Saturation Curve
    axes[1, 1].plot(x_sat, s_vals, color='magenta', lw=2.5)
    axes[1, 1].set_title('Saturation S-Curve')
    axes[1, 1].set_xlabel('Input Intensity (f090)')
    axes[1, 1].set_ylabel('Output Saturation (0-65535)')
    axes[1, 1].grid(True, alpha=0.3)

    # Value Curve (Shows symmetric V-shape)
    axes[1, 2].plot(x_val, v_vals, color='orange', lw=2.5)
    axes[1, 2].set_title('Symmetric Value/Lightness Curve')
    axes[1, 2].set_xlabel('Input Intensity (f150)')
    axes[1, 2].set_ylabel('Output Value (0-65535)')
    axes[1, 2].grid(True, alpha=0.3)
    # Highlight the zero line to show the symmetry point
    axes[1, 2].legend()

    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    histogram_analysis()
    plot_transfer_curves()
    plot_tone_curve()