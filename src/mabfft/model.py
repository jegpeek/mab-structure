"""The forward model: the predicted structure function of one window.

Each epoch's image is a slice of the 3D field at depth W, blurred by that epoch's PSF. For epochs i and j at lag D,

    S2_ij(D) = V_i + V_j - 2 C_ij(D) + noise,   C_ij(D) = int T_i*(k) T_j(k) S_ij(k) e^{2 pi i k.D} d^2k,   V_e = C_ee(0),

with S_ij the cross-spectrum of the two slices (the 3D spectrum integrated over the depth wavenumber, in closed form:
cross_spectrum) and T_e the epoch's transfer function (transfer). C_ij is one inverse FFT on a coarse k grid; the
cells around the singular k = 0 are integrated on a finer grid.

    psfs = load_psfs()
    w = prepare(data, J, sigma, s, psfs)          # everything that does not depend on the parameters, once
    S2 = model_s2(w, geom, alpha, A)              # the prediction at the fit points
"""
import json
import os

import astropy.io.fits
import numpy as np
import scipy.interpolate
import scipy.special

import mabfft.config
import mabsf.config
import mabsf.psf
import mabsf.sf


def cross_spectrum(KU, KV, geom, alpha, A, dW):
    """S_ij(k_perp): the 3D power spectrum A |L^T k|^-(3 + alpha) integrated over k_w with the phase of the depth
    offset dW between the two slices. With L upper triangular (the package's convention, mabsf.sf), the integral is a
    modified Bessel function K_nu, nu = 1 + alpha / 2 (checked against direct numerical integration to 2e-14).

    KU, KV : sky wavenumbers [cycles / ly] (arrays, not both zero);  geom : [s11, s22, s33, l12, l13, l23] of L [ly];
    alpha : spectral slope;  A : amplitude;  dW : W_j - W_i [ly]
    """
    s11, s22, s33, l12, l13, l23 = geom
    nu = 1 + alpha / 2
    a = s33 ** 2
    g = np.sqrt(((s11 * KU) ** 2 + (l12 * KU + s22 * KV) ** 2) / a)     # the in-plane part of |L^T k|, over s33
    prefactor = A * a ** -(nu + 0.5) * np.sqrt(np.pi) / scipy.special.gamma(nu + 0.5)
    # K_nu and the power laws under/overflow harmlessly far out in k, where the PSF has already removed the signal
    with np.errstate(over='ignore', under='ignore'):
        if dW == 0:                                             # the same slice: the k_w integral without a phase
            return prefactor * scipy.special.gamma(nu) * g ** (-2 * nu)
        b = (l13 * KU + l23 * KV) / s33                         # the ellipsoid's tilt towards the depth axis
        bessel = (np.pi * abs(dW) / g) ** nu * scipy.special.kv(nu, 2 * np.pi * g * abs(dW))
        return prefactor * 2 * np.exp(-2j * np.pi * b * dW) * bessel


def otf_interpolators(psf_oversampled, oversampling, n=1024):
    """The complex OTF (Fourier transform) of an oversampled PSF, re-centered on its centroid, as interpolators of its
    real and imaginary parts at points (u_y, u_x) [cycles / science pixel].

    psf_oversampled : 2D square PSF image;  oversampling : samples per science pixel (the file's OVERSAMP);
    n : FFT size (zero padding; sets the frequency resolution of the interpolation)
    """
    p = psf_oversampled / psf_oversampled.sum()                # unit total flux, so OTF(0) = 1
    m = p.shape[0]
    yy, xx = np.mgrid[:m, :m]
    cy, cx = (p * yy).sum(), (p * xx).sum()                    # the centroid
    padded = np.zeros((n, n))
    o = n // 2 - m // 2
    padded[o:o + m, o:o + m] = p
    f = np.fft.fftfreq(n)
    # the phase ramp moves the centroid (at padded pixel (cy + o, cx + o)) to the origin: no overall shift
    otf = np.fft.fft2(padded) * np.exp(2j * np.pi * (f[:, None] * (cy + o) + f[None, :] * (cx + o)))
    otf = np.fft.fftshift(otf)
    u = np.fft.fftshift(f) * oversampling                      # cycles per oversampled pixel -> per science pixel
    re = scipy.interpolate.RegularGridInterpolator((u, u), otf.real, bounds_error=False, fill_value=0.0)
    im = scipy.interpolate.RegularGridInterpolator((u, u), otf.imag, bounds_error=False, fill_value=0.0)
    return re, im


def load_psfs():
    """Per epoch (all 7): (OTF interpolators, M_e = d(mosaic col, row) / d(science x, y))."""
    with open(mabfft.config.GEOMETRY_FILE) as f:
        geo = json.load(f)
    out = []
    for e in range(1, mabfft.config.N_EPOCHS + 1):
        psf, header = astropy.io.fits.getdata(os.path.join(mabfft.config.PSF_DIR, 'epoch%d.fits' % e), 'OVERDIST',
                                              header=True)
        out.append((otf_interpolators(psf.astype(float), header['OVERSAMP']), np.asarray(geo[str(e)]['M_science'])))
    return out


def diagonal_sign(J):
    """The sign of the UV grid diagonal that the package's Delaunay triangulation of the (near-square) mosaic pixel grid
    splits its cells along: +1 if the (+1, +1) mosaic diagonal is the shorter in (U, V), else -1.

    J : the window's d(U, V) / d(mosaic col, row)
    """
    return 1.0 if np.hypot(*(J @ [1.0, 1.0])) < np.hypot(*(J @ [1.0, -1.0])) else -1.0


def transfer(psf, J, KU, KV, residual_sigma, interpolation='bilinear'):
    """The complex transfer function T_e at sky wavenumbers (KU, KV) [cycles / ly]: the optics, the detector pixel and
    the drizzle footprint, the mosaic pixel, a residual Gaussian, and the package's resampling onto the UV grid.

    psf : one element of load_psfs();  J : the window's d(U, V) / d(mosaic col, row) [ly / px];
    residual_sigma : the residual Gaussian's sigma [arcsec] (s['PSF_RESIDUAL_SIGMA']);
    interpolation : the resampling kernel: 'bilinear' (a tent, the model's) or 'triangle' (the package's actual
        linear interpolation on Delaunay triangles, the three-direction box spline; refitting the data with it moves
        alpha and the log axis ratios by <= 0.007 in any window)
    """
    (re, im), M = psf
    qc = J[0, 0] * KU + J[1, 0] * KV                          # q = J^T k: cycles per mosaic pixel, along columns
    qr = J[0, 1] * KU + J[1, 1] * KV                          #   ... and along rows
    ux = M[0][0] * qc + M[1][0] * qr                          # u = M^T q: cycles per science (detector) pixel
    uy = M[0][1] * qc + M[1][1] * qr
    pts = np.stack([uy, ux], -1)
    optics = re(pts) + 1j * im(pts)
    detector_and_drizzle = (np.sinc(ux) * np.sinc(uy)) ** 2   # two boxes of one detector pixel
    mosaic_pixel = np.sinc(qc) * np.sinc(qr)                  # one box of one mosaic pixel
    q_arcsec2 = (qc ** 2 + qr ** 2) / mabsf.psf.MOS_PX ** 2   # |q|^2 in (cycles / arcsec)^2
    residual = np.exp(-2 * np.pi ** 2 * residual_sigma ** 2 * q_arcsec2)
    tent = np.sinc(qc) ** 2 * np.sinc(qr) ** 2                # the resampling onto the UV grid, modeled as bilinear
    out = optics * detector_and_drizzle * mosaic_pixel * residual * tent
    if interpolation == 'triangle':
        triangle = np.sinc(qc) * np.sinc(qr) * np.sinc(qc + diagonal_sign(J) * qr)
        out = out / tent * triangle                           # tent > 0 inside |q| < 1
    return out


def fit_points(band_s2, s):
    """The package's fit points (mabsf.sf._fit_points), with the epoch-pair index of each point, which the package does
    not return. Returns (lags (n, 3) [ly] as (dU, dV, dW), log10 S2 (n,), pair index (n,) into band_s2['epoch_pairs']).

    band_s2 : output of mabsf.sf.band (the S2 cube cut to the fit band);  s : settings dict
    """
    cfg = mabfft.config.package_config(s)
    kw = mabsf.config.FIT_KW
    s2_cube, counts = band_s2['s2'], band_s2['n_counts']
    _, nv, nu = s2_cube.shape
    half = int(min(cfg.inner_uv, nu // 2, nv // 2))
    rows = slice(nv // 2 - half, nv // 2 + half)          # the lag grids are centered: zero lag at index n // 2
    cols = slice(nu // 2 - half, nu // 2 + half)
    DV, DU = np.meshgrid(band_s2['lag_dv'][rows], band_s2['lag_du'][cols], indexing='ij')
    offset = np.abs(np.arange(2 * half) - half)          # |lag| in pixels along each axis
    near_zero = (offset[:, None] <= kw['min_same_epoch_lag_pix']) & (offset[None, :] <= kw['min_same_epoch_lag_pix'])
    on_stride = np.zeros((2 * half, 2 * half), bool)
    on_stride[::cfg.stride, ::cfg.stride] = True
    lags, y, pair = [], [], []
    for k, (i, j) in enumerate(band_s2['epoch_pairs']):
        plane = s2_cube[k, rows, cols]                   # NaN outside the band (mabsf.sf.band)
        # well-sampled lags only, and (within one epoch) not the smallest, where pixel noise dominates
        use = np.isfinite(plane) & (counts[k, rows, cols] >= kw['min_n_fraction'] * counts[k].max()) & on_stride
        if i == j:
            use &= ~near_zero
        sel = use.ravel()
        lags.append(np.column_stack([DU.ravel()[sel], DV.ravel()[sel], np.full(sel.sum(), band_s2['lag_dw'][k])]))
        y.append(np.log10(np.maximum(plane, kw['s2_floor'])).ravel()[sel])
        pair.append(np.full(sel.sum(), k))
    lags, y, pair = np.concatenate(lags), np.concatenate(y), np.concatenate(pair)
    # the same points as the package's own selection, in the same order
    ref_lags, ref_y = mabsf.sf._fit_points(band_s2, cfg.inner_uv, kw['min_same_epoch_lag_pix'], kw['s2_floor'],
                                           kw['min_n_fraction'], cfg.stride)
    assert np.array_equal(lags, ref_lags) and np.array_equal(y, ref_y)
    return lags, y, pair


def noise_term(J, sigma, du, dv, iu, iv, pair, epoch_pairs, n):
    """Noise contribution to S2 at each fit point: sigma_i^2 + sigma_j^2 between epochs, 2 sigma_i^2 (1 - rho_n) within.

    J : Jacobian;  sigma : per-epoch noise rms;  du, dv : UV pixel [ly];  iu, iv : fit lags [px];
    pair : each point's pair index;  epoch_pairs : (n_pairs, 2) epoch indices;  n : the coarse grid size s['N']
    """
    assert n > 2 * max(np.abs(iu).max(), np.abs(iv).max())     # the periodic box is large enough that rho_n does not wrap
    KU, KV = np.meshgrid(np.fft.fftfreq(n, d=du), np.fft.fftfreq(n, d=dv))
    shape = mabsf.psf.transfer(KU, KV, J, *mabsf.psf.symmetric_sky_mtf())[1]       # the package's noise spectrum
    rho = np.real(np.fft.ifft2(shape))
    rho = rho / rho[0, 0]                            # its autocorrelation, 1 at zero lag; indexed [dv, du] in FFT order
    i, j = epoch_pairs[pair, 0], epoch_pairs[pair, 1]
    same_epoch = 2 * sigma[i] ** 2 * (1 - rho[iv % n, iu % n])
    return np.where(i == j, same_epoch, sigma[i] ** 2 + sigma[j] ** 2)


def fit_weights(lags, band, s):
    """The weight of each fit point. s['weighting']: '1/r' (the package's), '1/r2' or None (uniform);
    s.get('weight_lag', 'sky'): r is the sky part of the lag |(dU, dV)| ('sky', the package's) or the full lag
    |(dU, dV, dW)| ('3d'); either is floored at one lag pixel, as the package does.

    lags : (n, 3) fit-point lags [ly];  band : the band-limited S2 dict;  s : settings dict
    """
    if s.get('weight_lag', 'sky') == 'sky':
        return mabsf.sf._weights(lags, band, s['weighting'])     # the package's weights (any string but '1/r': 1/r^2)
    if s['weighting'] is None:
        return np.ones(len(lags))
    r = np.maximum(np.sqrt(np.sum(lags ** 2, axis=1)), abs(band['lag_du'][1] - band['lag_du'][0]))
    return 1.0 / r if s['weighting'] == '1/r' else 1.0 / r ** 2


def prepare(data, J, sigma, s, psfs, r_grid=None):
    """Everything about one window that does not depend on the model parameters: the measured S2 and its fit points and
    weights, the noise term, both k grids and every epoch's transfer function on them. Returns a dict of arrays.

    data : a window dict (mabfft.noise.load_window);  J : Jacobian;  sigma : noise rms of the window's epochs;
    s : settings dict;  psfs : the PSFs of the window's epochs (from load_psfs());
    r_grid : lag-radius grid of the band (the jackknife reuses the full window's, as the package does)
    """
    cfg = mabfft.config.package_config(s)
    n, ncell, nsub = s['N'], s['NCELL'], s['NSUB']
    s2 = mabsf.sf.compute_s2(data, assume_stationary=cfg.stationary, **mabsf.config.S2_KW)   # the measured S2
    r_grid = mabsf.sf.lag_radius(s2) if r_grid is None else r_grid
    band = mabsf.sf.band(s2, r_grid, cfg.rmin, cfg.rcut)                                     # cut to the fit band
    lags, y, pair = fit_points(band, s)
    du = float(s2['lag_du'][1] - s2['lag_du'][0])
    dv = float(s2['lag_dv'][1] - s2['lag_dv'][0])
    iu = np.rint(lags[:, 0] / du).astype(int)       # the lags lie on the pixel grid: integer pixel offsets
    iv = np.rint(lags[:, 1] / dv).astype(int)
    epoch_pairs = np.array(band['epoch_pairs'], int)
    used = np.unique(pair)                           # the pairs that have fit points
    assert np.all(np.asarray(band['lag_dw'], float) >= 0)   # W increases with epoch, so dw_values[0] below is 0
    # the distinct depth separations (0 first, for the variances); each pair points to its entry
    dw_values = np.unique(np.concatenate([[0.0], np.asarray(band['lag_dw'], float)[used]]))
    dw_index = np.searchsorted(dw_values, np.asarray(band['lag_dw'], float))
    # the coarse grid; its central cells get a placeholder k (their spectrum is zeroed in model_s2) to avoid k = 0
    ku = np.fft.fftfreq(n, d=du)
    kv = np.fft.fftfreq(n, d=dv)
    KU, KV = np.meshgrid(ku, kv)
    dku, dkv = ku[1], kv[1]
    central = (np.abs(np.rint(KU / dku)) <= ncell) & (np.abs(np.rint(KV / dkv)) <= ncell)
    KU = np.where(central, 1.0, KU)
    # the fine grid: cell-centered sub-points across the central (2 NCELL + 1)^2 cells
    sub = (np.arange((2 * ncell + 1) * nsub) + 0.5) / nsub - (ncell + 0.5)
    fu, fv = sub * dku, sub * dkv
    FU, FV = np.meshgrid(fu, fv)
    P = int(max(np.abs(iu).max(), np.abs(iv).max()))
    lag_px = np.arange(-P, P + 1)
    residual_sigma = s['PSF_RESIDUAL_SIGMA']
    interpolation = s.get('interpolation', 'bilinear')       # absent from DEFAULTS: the model's bilinear tent
    return dict(band=band, r_grid=r_grid, y=y, weights=fit_weights(lags, band, s),
                pair=pair, iu=iu, iv=iv, du=du, dv=dv, P=P, epoch_pairs=epoch_pairs, used=used, N=n,
                dw_values=dw_values, dw_index=dw_index, noise=noise_term(J, sigma, du, dv, iu, iv, pair, epoch_pairs, n),
                KU=KU, KV=KV, central=central, cell_area=dku * dkv, FU=FU, FV=FV, fine_area=dku * dkv / nsub ** 2,
                # Fourier sums at integer-pixel lags: e^{2 pi i k D} for each lag (rows) and fine-grid k (columns)
                Mu=np.exp(2j * np.pi * np.outer(lag_px * du, fu)), Mv=np.exp(2j * np.pi * np.outer(lag_px * dv, fv)),
                T=np.array([transfer(p, J, KU, KV, residual_sigma, interpolation) for p in psfs]),
                T_fine=np.array([transfer(p, J, FU, FV, residual_sigma, interpolation) for p in psfs]))


def model_s2(w, geom, alpha, A):
    """Predicted S2 (noise included) at the fit points of a prepared window.

    w : prepare() output;  geom : [s11, s22, s33, l12, l13, l23];  alpha, A : the spectrum
    """
    n = w['N']
    # the spectrum of every distinct depth separation, on both grids (the coarse grid's central cells set to 0)
    S_coarse = np.array([np.where(w['central'], 0.0, cross_spectrum(w['KU'], w['KV'], geom, alpha, A, d)) for d in w['dw_values']])
    S_fine = np.array([cross_spectrum(w['FU'], w['FV'], geom, alpha, A, d) for d in w['dw_values']])
    # each epoch's variance V_e = sum of |T_e|^2 S over both grids (dw_values[0] = 0: the same slice)
    variance = (np.sum(np.abs(w['T']) ** 2 * S_coarse[0].real, axis=(1, 2)) * w['cell_area']
                + np.sum(np.abs(w['T_fine']) ** 2 * S_fine[0].real, axis=(1, 2)) * w['fine_area'])
    out = np.empty(len(w['y']))
    for k in w['used']:
        i, j = w['epoch_pairs'][k]
        d = w['dw_index'][k]
        sel = w['pair'] == k
        iu, iv = w['iu'][sel], w['iv'][sel]
        # the covariance C_ij at every lag: one inverse FFT on the coarse grid (ifft2 divides by N^2, hence n * n) ...
        cov = np.real(np.fft.ifft2(np.conj(w['T'][i]) * w['T'][j] * S_coarse[d])) * n * n * w['cell_area']
        # ... plus the fine grid, summed directly at the needed lags
        cov_f = np.real(w['Mv'] @ (np.conj(w['T_fine'][i]) * w['T_fine'][j] * S_fine[d]) @ w['Mu'].T) * w['fine_area']
        # the coarse grid's lag step is one pixel, so lag iu pixels is index iu (FFT order wraps negative lags)
        covariance = cov[iv % n, iu % n] + cov_f[iv + w['P'], iu + w['P']]
        out[sel] = variance[i] + variance[j] - 2 * covariance
    return out + w['noise']
