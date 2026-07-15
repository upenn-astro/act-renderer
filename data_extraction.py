"""
data_extraction.py
------------------
Utility script for converting raw ACT telescope FITS files into lightweight
NumPy binary arrays for fast processing.

Workflow:
  1. Opens a FITS file and extracts the intensity map (index 0 of the primary HDU)
  2. Saves the full-resolution map as a .npy binary for fast reloading
  3. Creates a 1/4 resolution downsampled version (every 4th pixel) for testing
     without loading the full dataset into memory

Input:  ACT FITS map file (e.g. act_dr4dr6_coadd_AA_daynight_f090_map.fits)
Output: Full-resolution .npy and downsampled _small.npy binary files
"""

import numpy as np
from astropy.io import fits

# 1. Open the telescope FITS file and pull out index 0 (the intensity map)
filename = "act_dr4dr6_coadd_AA_daynight_f090_map.fits"

with fits.open(filename) as f:
    # hdul[0].data accesses the primary data matrix slice directly
    intensity_map = f[0].data[0] # Remove the first dimension of size 3 to get a 2D array

# Print the original dimensions to see what you're working with
# print("Original Map Shape:", intensity_map.shape)

# 2. Save the full-resolution map out as a lightning-fast NumPy binary

print("Full Resolution Map Shape:", intensity_map.shape)
np.save("act_dr4dr6_coadd_AA_daynight_f090_map_full.npy", intensity_map)

# 3. Create a 1/4 resolution version using basic array slicing
# [::4, ::4] skips every 4th pixel along both the vertical and horizontal axes
testing_map_small = intensity_map[::4, ::4]

print("Downsampled Test Map Shape:", testing_map_small.shape)
np.save("act_dr4dr6_coadd_AA_daynight_f090_map_small.npy", testing_map_small)