"""The pixel-noise estimate.

The pixel noise adds sigma_i^2 + sigma_j^2 to the S2 between epochs i and j, and 2 sigma_i^2 (1 - rho_n) within one
epoch, so the model needs each epoch's noise rms in each window. The optics cut off at 132-152 cycles/ly (depending
on direction), and the direct signal in NOISE_BAND is <= 4e-8 of the noise (checked on window r1414 c1192), so a window's
power there measures the noise. (Bright windows in epoch 6 show excess power at 155-175 cycles/ly, of unidentified
origin; it inflates sigma^2 by up to 26% (at most 6% in the other epochs), and changes the population values by
<= 0.0003 (any window's by <= 0.0014), checked by refitting with the noise measured in 140-155 cycles/ly only.)
One number per epoch converts that band power into the total noise variance: the ratio of the two, a k-space area in
(cycles/ly)^2, measured on blank sky (non-overlapping tiles clear of the cloud and of the analysis windows, with no
cloud signal at the fit scales).

    ratio = noise_ratio(s)                    # per epoch, from blank sky (cached)
    sigma = noise_sigma(data, s)              # per epoch, for one window
"""
import functools
import json
import os

import numpy as np

import mabfft.config
import mabsf.config
import mabsf.geometry
import mabsf.preprocess
import mabsf.psf


def whitened_power(img):
    """The power spectrum of an image, measured on its discrete Laplacian and divided by the Laplacian's response. The
    Laplacian suppresses the strong low-k cloud signal before the periodogram's taper, so little of it leaks into high
    k. Returns (P, |k|, k_U, k_V) [k in cycles / ly].

    img : 2D image, NaN where there is no data
    """
    lap = img[1:-1, 2:] + img[1:-1, :-2] + img[2:, 1:-1] + img[:-2, 1:-1] - 4 * img[1:-1, 1:-1]
    foot = np.isfinite(lap)
    P, KU, KV = mabsf.psf.power_spectrum_2d(np.where(foot, lap, 0.0), foot)    # the package's tapered periodogram
    # the Laplacian multiplies the power by 16 (sin^2(pi k_U du) + sin^2(pi k_V dv))^2
    response = 16 * (np.sin(np.pi * KU * mabsf.config.PIX_LY) ** 2 + np.sin(np.pi * KV * mabsf.config.PIX_LY) ** 2) ** 2
    with np.errstate(divide='ignore', invalid='ignore'):                   # response = 0 only at k = 0
        return P / response, np.hypot(KU, KV), KU, KV


def band_power(img, s):
    """Mean power spectral density of an image in s['NOISE_BAND']: pixel noise only.

    img : 2D image;  s : settings dict
    """
    P, k, _, _ = whitened_power(img)
    return np.mean(P[(k >= s['NOISE_BAND'][0]) & (k < s['NOISE_BAND'][1])])


def blank_noise_variance(img, J, s):
    """Total noise variance of a blank-sky image: its measured power at k >= NOISE_PLATEAU[0], plus, below that (where
    even blank sky has some large-scale structure), the package's noise spectrum scaled to match on NOISE_PLATEAU.

    img : 2D blank-sky image;  J : its Jacobian d(U, V) / d(mosaic col, row);  s : settings dict
    """
    P, k, KU, KV = whitened_power(img)
    N2 = mabsf.psf.transfer(KU, KV, J, *mabsf.psf.symmetric_sky_mtf())[1]    # the package's noise power spectrum
    plateau = (k >= s['NOISE_PLATEAU'][0]) & (k < s['NOISE_PLATEAU'][1])
    n0 = np.mean(P[plateau]) / np.mean(N2[plateau])                            # its amplitude, from the plateau
    dk2 = (KU[0, 1] - KU[0, 0]) * (KV[1, 0] - KV[0, 0])                        # the area of one k cell
    return (np.sum(P[k >= s['NOISE_PLATEAU'][0]]) + n0 * np.sum(N2[k < s['NOISE_PLATEAU'][0]])) * dk2


def blank_tile_corners(s):
    """Candidate blank-sky tiles: TILE px, on the analysis windows' lattice (so they overlap neither each other nor the
    windows), at least BLANK_MARGIN px from the cloud polygon and from every window. Returns their corners (n, 2).

    s : settings dict
    """
    tile, margin = mabfft.config.TILE, s['BLANK_MARGIN']
    polygon = mabsf.preprocess.polygon_mask()                  # the package's hand-drawn cloud outline
    r0, c0 = np.array(mabfft.config.WINDOWS[0]) % tile         # the lattice's offset
    found = []
    for r in range(r0, polygon.shape[0] - tile + 1, tile):
        for c in range(c0, polygon.shape[1] - tile + 1, tile):
            if polygon[max(r - margin, 0):r + tile + margin, max(c - margin, 0):c + tile + margin].any():
                continue                                       # too close to the cloud
            if any(abs(r - a) < tile + margin and abs(c - b) < tile + margin for a, b in mabfft.config.WINDOWS):
                continue                                       # too close to an analysis window
            found.append((r, c))
    return np.array(found, int)


def blank_tile_measurements(corner, s):
    """Per epoch, for one tile: its signal ratio P(BLANK_SIGNAL_BAND) / P(NOISE_BAND) (pure noise sets a floor; cloud
    raises it) and its calibration ratio (noise variance / band power); NaN where the epoch does not cover the tile.

    corner : (row, col);  s : settings dict
    """
    r, c = (int(x) for x in corner)
    tile = mabfft.config.TILE
    d = mabsf.preprocess.read_window(r, c, tile, epochs=list(range(mabfft.config.N_EPOCHS)), infill='mask',
                                     **mabsf.config.READ_KW)
    J, _ = mabsf.geometry.pixel_to_uv_jacobian(r, c, tile)
    signal, ratio = [], []
    for img in d['flux_epochs']:
        if np.isfinite(img).mean() < s['BLANK_COVERAGE']:
            signal.append(np.nan)
            ratio.append(np.nan)
            continue
        P, k, _, _ = whitened_power(img)
        noise = np.mean(P[(k >= s['NOISE_BAND'][0]) & (k < s['NOISE_BAND'][1])])
        signal.append(np.mean(P[(k >= s['BLANK_SIGNAL_BAND'][0]) & (k < s['BLANK_SIGNAL_BAND'][1])]) / noise)
        ratio.append(blank_noise_variance(img, J, s) / band_power(img, s))
    return signal, ratio


def calibration_settings(s):
    """The settings the blank-tile measurements depend on (stored with their cache).

    s : settings dict
    """
    return dict(epochs=list(range(mabfft.config.N_EPOCHS)), TILE=mabfft.config.TILE, infill='mask',
                READ_KW=mabsf.config.READ_KW, NOISE_BAND=list(s['NOISE_BAND']), NOISE_PLATEAU=list(s['NOISE_PLATEAU']),
                BLANK_MARGIN=s['BLANK_MARGIN'], BLANK_COVERAGE=s['BLANK_COVERAGE'],
                BLANK_SIGNAL_BAND=list(s['BLANK_SIGNAL_BAND']))


def calibration_measurements(s, path=None):
    """The blank-tile measurements, from the cache at path (made if missing; refused if made with other settings).
    Returns (corners (n, 2), signal ratio (n, 7), calibration ratio (n, 7)), NaN where an epoch does not cover a tile.

    s : settings dict;  path : cache file (None: mabfft.config.calibration_file(s))
    """
    if path is None:
        path = mabfft.config.calibration_file(s)
    settings = json.loads(json.dumps(calibration_settings(s)))
    if os.path.exists(path):
        with open(path) as f:
            cached = json.load(f)
        if cached['settings'] != settings:
            raise ValueError('%s was made with other settings: %s' % (path, cached['settings']))
        return np.array(cached['corners'], int), np.array(cached['signal'], float), np.array(cached['ratio'], float)
    corners = blank_tile_corners(s)
    measured = [blank_tile_measurements(corner, s) for corner in corners]
    signal = np.array([m[0] for m in measured], float)
    ratio = np.array([m[1] for m in measured], float)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(dict(settings=settings, corners=corners.tolist(), signal=signal.tolist(), ratio=ratio.tolist()), f)
    return corners, signal, ratio


def blank_tiles(s, path=None):
    """Which tiles each epoch covers, and which of those are blank (signal ratio below BLANK_SIGNAL_FACTOR x the
    epoch's median over its covered tiles). Returns (corners (n, 2), used (n, 7), covered (n, 7)).

    s : settings dict;  path : the measurements' cache file (None: mabfft.config.calibration_file(s))
    """
    corners, signal, _ = calibration_measurements(s, path)
    covered = np.isfinite(signal)
    threshold = np.array([s['BLANK_SIGNAL_FACTOR'] * np.median(signal[covered[:, e], e]) for e in range(signal.shape[1])])
    return corners, covered & (signal < threshold[None, :]), covered


@functools.lru_cache(None)
def _noise_ratio(key, path):
    """noise_ratio for the settings serialized in key (cached: computed once per process).

    key : json.dumps of the settings dict;  path : the measurements' cache file
    """
    s = json.loads(key)
    _, _, ratio = calibration_measurements(s, path)
    _, used, _ = blank_tiles(s, path)
    return np.nanmedian(np.where(used, ratio, np.nan), axis=0)


def noise_ratio(s, path=None):
    """Per epoch (all 7), the noise variance / band power of blank sky [(cycles/ly)^2]: the median over the epoch's
    blank tiles. The ratio is scale free, so it applies to the normalized data windows.

    s : settings dict;  path : the measurements' cache file (None: mabfft.config.calibration_file(s))
    """
    return _noise_ratio(json.dumps(s, sort_keys=True), path).copy()


def noise_sigma(data, s):
    """Per-epoch pixel-noise rms of a window: its band power times the blank-sky ratio of each of its epochs.

    data : a window dict with flux_epochs (the epochs s['epochs']);  s : settings dict
    """
    ratio = noise_ratio(s)[list(s['epochs'])]
    return np.sqrt(ratio * np.array([band_power(img, s) for img in data['flux_epochs']]))


def load_window(window, s):
    """One window, normalized by the package (each epoch scaled to a common rms), and its per-epoch noise rms in the
    same units.

    window : (row, col) corner of the tile [px];  s : settings dict
    """
    data = mabsf.preprocess.load_window(*mabfft.config.window_corner(window, s), mabfft.config.package_config(s))
    return data, noise_sigma(data, s)
