"""mabfft: the Fourier-space forward model of the Mab's structure function.

The 3D power spectrum P(k) = A |L^T k|^-(3 + alpha), integrated over depth in closed form, observed through each
epoch's PSF, pixels and resampling, with the pixel noise, fitted to the measured cross-epoch structure function of
each analysis window. The package mabsf supplies the data access, the geometry, the structure function,
its fit points, the jackknife blocks and the ML population mean.

Modules
    config   paths, the analysis windows, the settings dict (every choice a cached fit depends on)
    noise    the pixel-noise estimate: band power at 140-175 cycles/ly (at and beyond the diffraction cutoff), calibrated on blank sky
    model    the depth-integrated spectrum, the PSF transfer function, the predicted structure function
    fitting  the fit of one window, its jackknife, all windows (cached)
    shape    per-window results, the ML population values and their block-jackknife errors
    cli      the expensive step from the command line:  python -m mabfft fit

The plots are drawn in the notebooks, not here, so they can be changed there.
"""
__version__ = '0.1.0'
