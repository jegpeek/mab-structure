"""Paths, the analysis windows and the settings.

Every choice a cached fit depends on is one entry of a settings dict (DEFAULTS; vary it with dict(s, KEY=value)).
The dict is passed explicitly to every function that needs it, so a changed setting reaches parallel workers, and it
is stored with every cached fit, which is refused if read back under other settings (mabfft.fitting.read_cached).
"""
import json
import os

import mabsf.config
import mabsf.data

RESULTS = mabsf.data.results('fft')       # the cached fits and the noise calibration, shipped with the repository
PSF_DIR = os.path.join(mabsf.data.data_dir(), 'products', 'psf_stpsf')   # one STPSF PSF per epoch (scripts/psf_stpsf.py)
GEOMETRY_FILE = os.path.join(RESULTS, 'geometry.json')    # each epoch's detector orientation (scripts/psf_stpsf.py geom)
N_EPOCHS = mabsf.config.N_EPOCHS
TILE = mabsf.config.Config().size          # 150 px: the package's analysis windows; their corners name the windows
with open(os.path.join(mabsf.data.REPO, 'validation', 'targets.json')) as _f:
    WINDOWS = [tuple(w) for w in json.load(_f)['sample']['windows']]     # the 46 windows' (row, col) corners

START_MARGIN = 0.05          # a start of alpha this far inside its bounds, so the optimizer can move both ways
N_WORKERS = 5                # parallel fits (the laptop's memory limit; package: procs=6)
CALIBRATION_FILE = os.path.join(RESULTS, 'noise_calibration_blanktiles.json')   # the blank-tile measurements, cached

DEFAULTS = dict(
    model='fft-clean',
    # ---- the data and the fit band: the package's configuration, changed in the infill and the band
    epochs=list(range(N_EPOCHS)),
    infill='mask',           # infilled pixels (stars, galaxies) left out (package default 'draw1': used)
    rmin=0.024,              # ly: about the smallest depth separation between epochs (2-3), so the in-plane and the
                             #   cross-epoch lags cover the same scales (package: 0)
    rcut=mabsf.config.Config().rcut,   # 0.10 ly: the package's
    size=TILE, K=mabsf.config.Config().K, inner_uv=mabsf.config.Config().inner_uv,
    stride=mabsf.config.Config().stride, weighting=mabsf.config.Config().weighting,
    stationary=mabsf.config.Config().stationary,
    # ---- the model's k integral
    N=256,                   # coarse grid: N x N, the Fourier grid of a periodic box of N UV pixels
    NCELL=3,                 # the central (2 NCELL + 1)^2 coarse cells, around the singular k = 0, ...
    NSUB=16,                 # ... resampled NSUB x NSUB times finer (even, so no point falls on k = 0)
    # ---- the telescope
    PSF_RESIDUAL_SIGMA=0.010,    # arcsec: the extra Gaussian the stars need on top of the STPSF model
    # ---- the fit
    ALPHA_RANGE=[-1.9, 1.5],     # the model needs -2 < alpha < 2
    MAX_NFEV=200,                # cost evaluations per fit (scipy's nfev)
    DIFF_STEP=1e-4,              # relative step of the numerical derivatives (forward differences)
    RESIDUAL_SCALE=mabsf.config.FIT_KW['noise_scale_dex'],   # 0.1 dex: the package's constant residual scale
    # ---- the pixel noise
    noise='band power above the diffraction cutoff, calibrated on blank sky (noise_sigma)',
    NOISE_BAND=[140.0, 175.0],   # cycles/ly: at and beyond the diffraction cutoff (132-152), where the noise dominates
    NOISE_PLATEAU=[60.0, 105.0], # cycles/ly: where blank sky follows the package's noise spectrum (to 8%)
    blank='non-overlapping tiles, per epoch',
    BLANK_MARGIN=50,             # px: blank tiles this far from the cloud polygon and from every analysis window
    BLANK_COVERAGE=0.95,         # a tile serves an epoch if this fraction of its pixels has data in that epoch
    BLANK_SIGNAL_BAND=[10.0, 40.0],   # cycles/ly: the fit scales; cloud signal there marks a tile as not blank
    BLANK_SIGNAL_FACTOR=1.5,     # blank if that signal is below this factor x the epoch's median over its tiles
)


def package_config(s):
    """The package's configuration (mabsf.config.Config) for a settings dict: its window size, epochs, infill, fit band
    and S2 choices.

    s : settings dict (DEFAULTS or a variant)
    """
    return mabsf.config.Config(infill=s['infill'], rmin=s['rmin'], rcut=s['rcut'], size=s['size'],
                               epochs=tuple(s['epochs']))


def calibration_file(s):
    """The cache of the blank-tile measurements for a settings dict: CALIBRATION_FILE for the default NOISE_BAND,
    else with the band in its name (noise_calibration_blanktiles_band<lo>-<hi>.json).

    s : settings dict
    """
    if list(s['NOISE_BAND']) == DEFAULTS['NOISE_BAND']:
        return CALIBRATION_FILE
    return CALIBRATION_FILE.replace('.json', '_band%g-%g.json' % tuple(s['NOISE_BAND']))


def out_dir(s):
    """The directory of a settings dict's fits of the data: data_rmin<rmin>_rcut<rcut>_blanktiles (data5_... for
    epochs 1-5; prefixed infill-<infill>_ or size<size>_ for those variants).

    s : settings dict
    """
    prefix = ('' if s['infill'] == 'mask' else 'infill-%s_' % s['infill']) + ('' if s['size'] == TILE else 'size%d_' % s['size'])
    data = 'data' if len(s['epochs']) == N_EPOCHS else 'data%d' % len(s['epochs'])
    return os.path.join(RESULTS, prefix + '%s_rmin%g_rcut%g_blanktiles' % (data, s['rmin'], s['rcut']))


def window_corner(window, s):
    """Corner of the fitted region of size s['size'] centered on the analysis window (tile) with corner `window`.

    window : (row, col) corner of the tile [px];  s : settings dict
    """
    offset = (s['size'] - TILE) // 2
    return window[0] - offset, window[1] - offset
