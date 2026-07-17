# act-renderer
This pipeline takes multi-frequency astronomical data maps (90 GHz, 150 GHz, and 220 GHz) from the ACT-Planck DR6.02 dataset and blends them into a standard RGB image.

It uses a custom piecewise curve to scale the numbers so that faint background details stay visible without letting bright stars or the galactic center blow out into solid white blocks.

**Developed by:** Talen Sun, Mathew Madhavacheril, and Josh Borrow

---

## Script Files
1. `data_extraction.py`: Runs first to open the huge full-sky FITS files and includes the option to downsample to 1/4 size to avoid lag. Saves as fast loading NumPy `.npy` array. Every pixel value in the raw arrays are measured in micro-Kelvin (μK). 
2. `straight_rgb.py`: **[FINAL]** Smooths out noise, scales the data through our custom log curve, and directly maps the 90, 150, and 220 GHz bands into a high-detail RGB image.
3. `tone_curve.py`: Contains the math functions that scale the data, and creates plots to check both the function behavior and the outputed color map. This script was our initial attempt to map the raw data from HSV to RGB in order to maintain a color gradient of two colors (blue and orange). However, we found that translating the data through HSV back to RGB clipped some of the fine cosmic details. 
4. `split_tone_curve.py`: Scales the data across separate chunks so that huge files can be processed without crashing memory, and adds in a filter to locate the point sources that were lost in the HSV/RGB transition. The script was an attempt to refine the two color gradient map, where point sources popped out in pink. 

## How the piecewise curve works
Instead of using a simple multiplier that clips bright values, the data scaling is split into two parts at a set threshold point (`T_high`).

* `f_low`: (Below `T_high`), Data scaling is hyperbolic (roughly linear except when very close to 0); this allows for the CMB texture to stay visible 
* `f_high`: (Above `T_high`), Data scaling is a logarithmic curve; allows structural detail in galactic core to be visible
* `T_low`: Sets the absolute black point floor 
* `V_cmb`: The output value when T_high is the input
* `T_sat`: Sets the absolute white point ceiling; any raw data above this point is outputted as white
* `n`: Controls the scaling factor or strength of the logarithmic curve
* `MAX_VAL`: The maximum possible digital value for a 16-bit color channel (65535)

## Other internal variables 
* `delta`: The hyperbolic smoothing parameter around 0 µK; it rounds off the sharp corner at 0 µK so that negative instrumentation noise doesn't turn into glitchy black pixels.
* `x_smooth`: The output of the rounding filter
* `x_at_thresh`: The new input value at `T_high` because x_smooth bends the data slightly

## Setup & Running

### 1. Add Data Files
Because the raw `.fits` and `.npy` data files are too large for GitHub, you need to download them separately and place them in this folder.

### 2. Install Dependencies
Run this in your terminal to install the required libraries:
```bash
pip install numpy scipy matplotlib pillow astropy tifffile
