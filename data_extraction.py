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
#np.save("act_dr4dr6_coadd_AA_daynight_f150_map_full.npy", intensity_map)


# 3. Create a 1/4 resolution version using basic array slicing
# [::4, ::4] skips every 4th pixel along both the vertical and horizontal axes
testing_map_small = intensity_map[::4, ::4]

print("Downsampled Test Map Shape:", testing_map_small.shape)

# Save the small version out for quick testing loops
np.save("act_dr4dr6_coadd_AA_daynight_f090_map_small.npy", testing_map_small)