"""The fit of one window, its jackknife, and all windows.

Objective (the package's): minimize sum_n w_n [log10 S2_data,n - log10 S2_model,n]^2 / (0.1 dex)^2 over the fit
points, with w_n = 1 / |D_n| (the sky part of the lag, floored at one pixel). Parameters ln s11, ln s22, l12, l13,
l23, alpha, ln A; s33 follows from det L, which is fixed (only the shape of L is constrained). The start is the
package's own fit of the window. The uncertainty is a jackknife: the window is cut into K x K = 4 x 4 blocks, each
left out in turn, and the fit repeated from the central result.

    record = fit_window(window, s)            # cached in mabfft.config.out_dir(s)
    records = fit_windows(s)                  # all 46, in parallel
"""
import json
import os

import numpy as np
import scipy.optimize
from joblib import Parallel, delayed

import mabfft.config
import mabfft.model
import mabfft.noise
import mabsf.fitting
import mabsf.geometry
import mabsf.sf


def uv_jacobian(window, s):
    """The window's d(U, V) / d(mosaic col, row) [ly / px]: how the sky's pixel grid maps onto the dust plane.

    window : (row, col) corner of the tile [px];  s : settings dict
    """
    return np.asarray(mabsf.geometry.pixel_to_uv_jacobian(*mabfft.config.window_corner(window, s), s['size'])[0])


def unpack(q, det0):
    """Parameter vector [ln s11, ln s22, l12, l13, l23, alpha, ln A] -> (geom, alpha, A), with s33 = det0 / (s11 s22).

    q : parameters;  det0 : the fixed det L
    """
    s11, s22 = np.exp(q[0]), np.exp(q[1])
    return [s11, s22, det0 / (s11 * s22), q[2], q[3], q[4]], float(q[5]), float(np.exp(q[6]))


def pack(params):
    """Parameter dict (s11 ... l23, alpha, A) -> parameter vector, and det L.

    params : dict with mabsf.sf.GEOM_KEYS, alpha and A
    """
    q = [np.log(params['s11']), np.log(params['s22']), params['l12'], params['l13'], params['l23'], params['alpha'],
         np.log(params['A'])]
    return np.array(q), params['s11'] * params['s22'] * params['s33']


def scaled_residuals(w, model, residual_scale):
    """sqrt(weight) x (log10 S2_data - log10 S2_model) / residual_scale at every fit point.

    w : mabfft.model.prepare() output;  model : model S2 at the fit points;  residual_scale : s['RESIDUAL_SCALE']
    """
    # the floor only guards against a non-positive model at wild trial parameters (the model is positive)
    return np.sqrt(w['weights']) * (w['y'] - np.log10(np.maximum(model, 1e-30))) / residual_scale


def residuals(q, w, det0, residual_scale):
    """The fit's residual vector at parameters q.

    q : parameters;  w : prepare() output;  det0 : the fixed det L;  residual_scale : s['RESIDUAL_SCALE']
    """
    geom, alpha, A = unpack(q, det0)
    return scaled_residuals(w, mabfft.model.model_s2(w, geom, alpha, A), residual_scale)


def starting_point(w, s):
    """The geometry and alpha of the package's own fit of the window; A from the data (the package's amplitude, also
    called A, multiplies its power law in S2, not the power spectrum, so it cannot be used). The package bounds
    alpha >= 0.001, so the start is never negative; the fit itself is free within s['ALPHA_RANGE'].

    w : prepare() output;  s : settings dict
    """
    lo, hi = s['ALPHA_RANGE']
    pkg = mabsf.fitting._one(w['band'], mabfft.config.package_config(s), ('A',))
    geom = [pkg[k] for k in mabsf.sf.GEOM_KEYS]
    alpha = float(np.clip(pkg['alpha'], lo + mabfft.config.START_MARGIN, hi - mabfft.config.START_MARGIN))
    signal = 10 ** w['y'] - w['noise']                                   # measured S2 minus the noise term
    unit = mabfft.model.model_s2(w, geom, alpha, 1.0) - w['noise']       # model signal for A = 1
    ok = signal > 0
    return dict(zip(mabsf.sf.GEOM_KEYS, geom), alpha=alpha, A=float(np.median(signal[ok] / unit[ok])))


def bounds(s):
    """Lower and upper bounds of the parameter vector: only alpha is bounded.

    s : settings dict
    """
    lower = [-np.inf] * 5 + [s['ALPHA_RANGE'][0], -np.inf]
    upper = [np.inf] * 5 + [s['ALPHA_RANGE'][1], np.inf]
    return lower, upper


def summarize(geom, alpha, A, result):
    """The package's derived quantities (axis ratios, angles, drift, in-plane shape) plus A, chi2, n, success.

    geom, alpha, A : fitted parameters;  result : scipy least_squares result
    """
    out = mabsf.sf.scalars(dict(zip(mabsf.sf.GEOM_KEYS, geom), alpha=alpha))
    out.update(A=A, chi2=float(np.sum(result.fun ** 2)), n=int(result.fun.size), success=bool(result.success))
    return out


def fit(w, start, s):
    """Least-squares fit from a start dict (s11 ... l23, alpha, A); returns summarize().

    w : prepare() output;  start : starting parameters;  s : settings dict
    """
    q0, det0 = pack(start)
    r = scipy.optimize.least_squares(residuals, q0, args=(w, det0, s['RESIDUAL_SCALE']), bounds=bounds(s),
                                     x_scale='jac', diff_step=s['DIFF_STEP'], max_nfev=s['MAX_NFEV'])
    return summarize(*unpack(r.x, det0), r)


# ---------------------------------------------------------------------------------------------------- caching
def read_cached(path, s):
    """A cached record, or None if there is none. Refuses one made with other settings.

    path : JSON file;  s : the settings it must have been made with
    """
    if not os.path.exists(path):
        return None
    with open(path) as f:
        record = json.load(f)
    if record.get('settings') != json.loads(json.dumps(s)):
        raise ValueError('%s was made with other settings: %s' % (path, record['settings']))
    return record


def write_record(path, record, s):
    """Write a record atomically (a crash cannot leave a half-written cache file), with the settings.

    path : JSON file;  record : dict;  s : settings dict
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + '.tmp', 'w') as f:
        json.dump(dict(record, settings=s), f, default=float)
    os.replace(path + '.tmp', path)


def window_psfs(s):
    """The PSFs of the epochs s['epochs'], in order.

    s : settings dict
    """
    psfs = mabfft.model.load_psfs()
    return [psfs[e] for e in s['epochs']]


def fit_window(window, s, out_dir=None):
    """Central fit and K x K jackknife of one window; cached. Returns the record.

    window : (row, col) corner of the tile [px];  s : settings dict;  out_dir : cache directory (default
    mabfft.config.out_dir(s))
    """
    window = tuple(int(x) for x in window)
    path = os.path.join(mabfft.config.out_dir(s) if out_dir is None else out_dir, 'r%d_c%d.json' % window)
    record = read_cached(path, s)
    if record is not None:
        return record
    psfs = window_psfs(s)
    data, sigma = mabfft.noise.load_window(window, s)
    J = uv_jacobian(window, s)
    w = mabfft.model.prepare(data, J, sigma, s, psfs)
    start = starting_point(w, s)
    central = fit(w, start, s)
    jk_start = {k: central[k] for k in mabsf.sf.GEOM_KEYS + ['alpha', 'A']}   # each jackknife fit starts here
    samples = []
    k = s['K']
    for i in range(k):
        for j in range(k):
            # the package's delete_block blanks block (i, j) in every epoch; the band uses the full window's lag grid
            w_ij = mabfft.model.prepare(mabsf.fitting.delete_block(data, i, j, k), J, sigma, s, psfs, r_grid=w['r_grid'])
            samples.append(fit(w_ij, jk_start, s))
    record = dict(row=window[0], col=window[1], central=central, samples=samples, start=start)
    write_record(path, record, s)
    return record


def fit_windows(s, out_dir=None, procs=mabfft.config.N_WORKERS, windows=mabfft.config.WINDOWS):
    """fit_window for every analysis window, in parallel; the records in the order of windows.

    s : settings dict;  out_dir : as fit_window;  procs : parallel processes;  windows : (row, col) corners
    """
    return Parallel(n_jobs=procs)(delayed(fit_window)(window, s, out_dir) for window in windows)
